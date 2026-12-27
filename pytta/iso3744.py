# -*- coding: utf-8 -*-
"""
Sound power level from sound pressure over a reflecting plane, ISO 3744.

The engineering method for an essentially free field over a reflecting
plane: the sound pressure level is measured at microphone positions on a
surface that envelops the source, a hemisphere or a parallelepiped, and

    L_W = L_pf + 10 lg(S / S0),        L_pf = L'_p - K1 - K2

where L'_p is the level averaged over the measurement surface of area S,
K1 the correction for background noise, K2 the correction for the sound
reflected by the room, and S0 = 1 m2.

The clauses and equations were read in ISO 3744:1994, the second edition.
The standard was revised in 2010, and that text was not at hand: its
criteria for K1 and K2 may differ from the ones here, which are those of
1994 and can be changed in the arguments. The positions of the microphones
on each surface are in Annexes B and C of the standard and are not checked.

Available functions:

    >>> pytta.iso3744.hemisphere_area(radius)
    >>> pytta.iso3744.parallelepiped_area(l1, l2, l3, d)
    >>> pytta.iso3744.surface_level(levels)
    >>> pytta.iso3744.background_correction(Lp, Lbackground)
    >>> pytta.iso3744.absorption_area(volume, T)
    >>> pytta.iso3744.environmental_correction(S, A)
    >>> pytta.iso3744.sound_power_level(levels, background, S, K2)
"""

import numpy as np


__all__ = ['hemisphere_area', 'parallelepiped_area', 'surface_level',
           'background_correction', 'absorption_area',
           'environmental_correction', 'sound_power_level']


def hemisphere_area(radius):
    """
    Area S = 2 pi r^2 of the hemispherical measurement surface of radius
    r, in metres, over one reflecting plane (7.2).
    """
    return 2 * np.pi * radius**2


def parallelepiped_area(l1, l2, l3, d=1.):
    """
    Area of the parallelepiped measurement surface over one reflecting
    plane, S = 4 (a b + b c + c a), with a = 0,5 l1 + d, b = 0,5 l2 + d
    and c = l3 + d (Equation 3).

    Parameters (default), (type):
    ------------------------------

        * l1, l2, l3 (), (float):
            length, width and height of the reference box, the smallest
            box that just encloses the source, in metres;

        * d (1.), (float):
            measurement distance between the reference box and the
            measurement surface, in metres. The preferred value is 1 m
            and it is at least 0,25 m;

    Return (type):
    --------------

        * S (float):
            area of the measurement surface, in m2.
    """
    if d < 0.25:
        raise ValueError("The measurement distance is at least 0,25 m.")
    a, b, c = 0.5 * l1 + d, 0.5 * l2 + d, l3 + d
    return 4 * (a * b + b * c + c * a)


def surface_level(levels, axis=0):
    """
    Sound pressure level averaged over the measurement surface, for
    microphone positions associated with equal areas (Equations 4 and 5):
    L = 10 lg(1/N sum(10^(0,1 Li))).

    Parameters (default), (type):
    ------------------------------

        * levels (), (array-like):
            levels in dB, e.g. (positions, bands);

        * axis (0), (int):
            axis of the microphone positions;

    Return (type):
    --------------

        * L (ndarray):
            surface-averaged level of each band, in dB.
    """
    levels = np.asarray(levels, dtype=float)
    return 10 * np.log10(np.mean(10**(0.1 * levels), axis=axis))


def background_correction(Lp, Lbackground):
    """
    Correction K1 for background noise (8.2).

    With the difference dL between the surface-averaged levels with the
    source in operation and of the background noise alone:

        * above 15 dB, no correction;
        * from 6 dB to 15 dB, K1 = -10 lg(1 - 10^(-0,1 dL)), Equation (7);
        * below 6 dB, the measurement does not meet the standard. The
          correction is limited to 1,3 dB, and the result is an upper
          bound of the level of the source.

    Parameters (default), (type):
    ------------------------------

        * Lp (), (array-like):
            surface-averaged level with the source in operation, in dB;

        * Lbackground (), (array-like):
            surface-averaged level of the background noise, in dB;

    Return (type):
    --------------

        * K1 (ndarray):
            correction of each band, in dB;

        * valid (ndarray of bool):
            True where the difference is 6 dB or more.
    """
    difference = np.asarray(Lp, dtype=float) \
        - np.asarray(Lbackground, dtype=float)
    difference = np.atleast_1d(difference)
    K1 = np.zeros(difference.shape)
    correct = (difference >= 6) & (difference <= 15)
    K1[correct] = -10 * np.log10(1 - 10**(-0.1 * difference[correct]))
    K1[difference < 6] = 1.3
    return K1, difference >= 6


def absorption_area(volume, T):
    """
    Equivalent sound absorption area of the test room, in m2, from its
    volume in m3 and its reverberation time in s: A = 0,16 V / T
    (Annex A, A.4.2).
    """
    return 0.16 * volume / np.asarray(T, dtype=float)


def environmental_correction(S, A, limit=2.):
    """
    Environmental correction K2 from the absorption of the room.

    K2 = 10 lg(1 + 4 S / A), Equation (A.2). The measurement meets
    ISO 3744:1994 where K2 is at most 2 dB.

    Parameters (default), (type):
    ------------------------------

        * S (), (float):
            area of the measurement surface, in m2;

        * A (), (array-like):
            equivalent sound absorption area of the room, in m2, from
            `absorption_area`;

        * limit (2.), (float):
            largest K2 that the standard accepts, in dB;

    Return (type):
    --------------

        * K2 (ndarray):
            correction of each band, in dB;

        * valid (ndarray of bool):
            True where K2 is within the limit.
    """
    K2 = 10 * np.log10(1 + 4 * S / np.atleast_1d(np.asarray(A, dtype=float)))
    return K2, K2 <= limit


def sound_power_level(levels, background, S, K2=0., limit=2.):
    """
    Sound power level by ISO 3744, from the levels at the microphone
    positions.

    Parameters (default), (type):
    ------------------------------

        * levels (), (array-like):
            sound pressure levels with the source in operation, in dB,
            (positions, bands);

        * background (), (array-like):
            levels of the background noise at the same positions, in dB;

        * S (), (float):
            area of the measurement surface, in m2, from
            `hemisphere_area` or `parallelepiped_area`;

        * K2 (0.), (float | array-like):
            environmental correction of each band, in dB, from
            `environmental_correction` or from a reference sound source
            (Equation A.1). Zero is for a free field over a reflecting
            plane;

        * limit (2.), (float):
            largest K2 that the standard accepts, in dB;

    Return (type):
    --------------

        * result (dict):

            - 'LW': sound power level of each band, in dB re 1 pW,
              Equation (9);
            - 'Lpf': surface sound pressure level, Equation (8);
            - 'Lp': level averaged over the surface, uncorrected;
            - 'K1', 'K2': the corrections that were applied;
            - 'valid': True where the background noise is at least 6 dB
              below and K2 is within the limit.
    """
    Lp = np.atleast_1d(surface_level(levels))
    K1, quiet = background_correction(Lp, surface_level(background))
    K2 = np.broadcast_to(np.asarray(K2, dtype=float), Lp.shape)
    Lpf = Lp - K1 - K2
    return {'LW': Lpf + 10 * np.log10(S), 'Lpf': Lpf, 'Lp': Lp, 'K1': K1,
            'K2': np.array(K2), 'valid': quiet & (K2 <= limit)}
