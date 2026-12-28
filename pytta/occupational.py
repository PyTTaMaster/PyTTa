# -*- coding: utf-8 -*-
"""
Occupational exposure to noise by the Brazilian criteria.

Two documents are used in Brazil, and they do not give the same result:

    * NR 15, Annexes 1 and 2 (Portaria MTb 3.214 of 1978), the legal
      criterion for unhealthy work. 85 dB(A) is allowed for 8 hours, and
      the allowed time is halved for every 5 dB(A) more, with the times of
      its own table;
    * NHO 01 of FUNDACENTRO (2001), the occupational hygiene standard,
      with the same 85 dB(A) for 8 hours and the time halved for every
      3 dB(A) more (q = 3), a threshold of integration of 80 dB(A), an
      action level and the normalized exposure level NEN.

NHO 01 itself says that its results may differ from those of NR 15. A
report has to state which criterion it follows.

The functions take the levels and the times of each situation of the
working day, as read with a sound level meter (A-weighting, Slow), or the
dose given by a dosimeter. The texts were read in NR 15 and in NHO 01. The
measurement uncertainty and the strategies of ISO 9612 are not covered.

Available functions:

    >>> pytta.occupational.nr15_time(level)
    >>> pytta.occupational.nr15_dose(levels, minutes)
    >>> pytta.occupational.nho01_time(level)
    >>> pytta.occupational.nho01_dose(levels, minutes)
    >>> pytta.occupational.exposure_level(dose, minutes)
    >>> pytta.occupational.normalized_exposure_level(NE, minutes)
    >>> pytta.occupational.dose_from_level(NE, minutes)
    >>> pytta.occupational.nho01_judgement(NEN)
    >>> pytta.occupational.impact_peak_limit(numImpacts)
"""

import numpy as np


__all__ = ['NR15_TABLE', 'NR15_IMPACT', 'nr15_time', 'nr15_dose',
           'nho01_time', 'nho01_dose', 'exposure_level',
           'normalized_exposure_level', 'dose_from_level',
           'nho01_judgement', 'impact_peak_limit']

#: NR 15, Annex 1: level in dB(A) and maximum daily exposure in minutes.
NR15_TABLE = ((85, 480), (86, 420), (87, 360), (88, 300), (89, 270),
              (90, 240), (91, 210), (92, 180), (93, 160), (94, 135),
              (95, 120), (96, 105), (98, 75), (100, 60), (102, 45),
              (104, 35), (105, 30), (106, 25), (108, 20), (110, 15),
              (112, 10), (114, 8), (115, 7))

#: NR 15, Annex 2: limits for impact noise, in dB, by the reading used.
NR15_IMPACT = {'linear_impact': 130, 'C_fast': 120,
               'grave_risk_linear_impact': 140, 'grave_risk_C_fast': 130}


def nr15_time(level):
    """
    Maximum daily exposure allowed by NR 15, Annex 1, in minutes.

    A level between two of the table takes the time of the next higher
    one (item 4). Below 85 dB(A) there is no limit, and above 115 dB(A)
    no exposure is allowed without protection (item 5).

    Parameters (default), (type):
    ------------------------------

        * level (), (float):
            noise level in dB(A), read with Slow time weighting;

    Return (type):
    --------------

        * minutes (float):
            allowed time: np.inf below 85 dB(A) and 0 above 115 dB(A).
    """
    if level < 85:
        return np.inf
    for limit, minutes in NR15_TABLE:
        if level <= limit:
            return float(minutes)
    return 0.


def nr15_dose(levels, minutes):
    """
    Combined effect of the exposures of a day by NR 15, Annex 1, item 6:
    the sum of C_n / T_n, the time at each level over the time allowed at
    it. Above 1 the exposure is over the limit of tolerance.

    Parameters (default), (type):
    ------------------------------

        * levels (), (array-like):
            level of each situation of the day, in dB(A);

        * minutes (), (array-like):
            time spent in each one, in minutes;

    Return (type):
    --------------

        * dose (float):
            the sum of the fractions, np.inf when a level is above
            115 dB(A).
    """
    levels, minutes = np.atleast_1d(levels), np.atleast_1d(minutes)
    if levels.shape != minutes.shape:
        raise ValueError("One time is needed for each level.")
    dose = 0.
    for level, time in zip(levels, minutes):
        allowed = nr15_time(level)
        if time > 0:
            dose += np.inf if allowed == 0 else time / allowed
    return float(dose)


def nho01_time(level):
    """
    Maximum daily exposure allowed by NHO 01, Table 1, in minutes:
    480 / 2^((L - 85) / 3), with a level between two of the table taken
    as the next higher whole number (5.1.1.2). Below 80 dB(A) the
    exposure does not count, and 115 dB(A) is the ceiling.

    Parameters (default), (type):
    ------------------------------

        * level (), (float):
            noise level in dB(A);

    Return (type):
    --------------

        * minutes (float):
            allowed time: np.inf below 80 dB(A) and 0 above 115 dB(A).
    """
    if level < 80:
        return np.inf
    if level > 115:
        return 0.
    return float(480 / 2**((np.ceil(level) - 85) / 3))


def nho01_dose(levels, minutes):
    """
    Daily dose by NHO 01, in percent: 100 times the sum of C_n / T_n with
    the times of `nho01_time` (5.1.1.2). The limit of exposure is a dose
    of 100 %, and the action level a dose of 50 %.

    Parameters (default), (type):
    ------------------------------

        * levels (), (array-like):
            level of each situation of the day, in dB(A);

        * minutes (), (array-like):
            time spent in each one, in minutes;

    Return (type):
    --------------

        * dose (float):
            daily dose in percent, np.inf when a level is above the
            ceiling of 115 dB(A).
    """
    levels, minutes = np.atleast_1d(levels), np.atleast_1d(minutes)
    if levels.shape != minutes.shape:
        raise ValueError("One time is needed for each level.")
    dose = 0.
    for level, time in zip(levels, minutes):
        allowed = nho01_time(level)
        if time > 0:
            dose += np.inf if allowed == 0 else time / allowed
    return float(100 * dose)


def exposure_level(dose, minutes):
    """
    Exposure level NE = 10 lg(480 / TE x D / 100) + 85 dB (NHO 01, 5.1),
    from the daily dose D in percent and the duration TE of the working
    day in minutes.
    """
    return float(10 * np.log10(480 / minutes * dose / 100) + 85)


def normalized_exposure_level(NE, minutes):
    """
    Normalized exposure level NEN = NE + 10 lg(TE / 480) dB (NHO 01,
    5.1.2): the exposure level taken to a standard day of 8 hours, to
    compare with the limit of 85 dB(A).
    """
    return float(NE + 10 * np.log10(minutes / 480))


def dose_from_level(NE, minutes):
    """
    Daily dose D = TE / 480 x 100 x 2^((NE - 85) / 3), in percent (NHO 01,
    5.1), from the exposure level NE and the duration TE of the working
    day in minutes.
    """
    return float(minutes / 480 * 100 * 2**((NE - 85) / 3))


def nho01_judgement(NEN):
    """
    Where a normalized exposure level stands against NHO 01, 5.1.2:
    'above the limit' over 85 dB(A), 'above the action level' over
    82 dB(A), and 'acceptable' otherwise.
    """
    if NEN > 85:
        return 'above the limit'
    return 'above the action level' if NEN > 82 else 'acceptable'


def impact_peak_limit(numImpacts):
    """
    Highest peak level allowed for impact noise by NHO 01, 5.2.

    Np = 160 - 10 lg(n) dB(Lin), for n impacts in the working day, and
    never above the ceiling of 140 dB(Lin). The action level is 3 dB
    below Np. With more than 10 000 impacts a day the noise is assessed
    as continuous.

    Parameters (default), (type):
    ------------------------------

        * numImpacts (), (int):
            number of impacts or impulses in the working day;

    Return (type):
    --------------

        * limit (float):
            highest peak level allowed, in dB(Lin);

        * action (float):
            action level, in dB(Lin).
    """
    if numImpacts < 1:
        raise ValueError("At least one impact is needed.")
    if numImpacts > 10000:
        raise ValueError("With more than 10 000 impacts a day the noise is "
                         "assessed as continuous or intermittent.")
    limit = min(160 - 10 * np.log10(numImpacts), 140.)
    return float(limit), float(limit - 3)
