# -*- coding: utf-8 -*-
"""
Attenuation of sound during propagation outdoors, ISO 9613-2:1996.

The general method of calculation gives the octave-band sound pressure
level at a receiver from the sound power level of a point source, for
downwind propagation (Clause 5):

    L_fT(DW) = L_W + D_c - A,       A = A_div + A_atm + A_gr + A_bar + A_misc

in the eight octave bands from 63 Hz to 8 kHz (Equations 3 and 4). This
module has the terms of Clause 7 and the meteorological correction of
Clause 8:

    * geometrical divergence (7.1);
    * atmospheric absorption (7.2), from the coefficient of ISO 9613-1 or
      of Table 2;
    * ground effect, by the general method (7.3.1) and by the alternative
      method for A-weighted levels (7.3.2);
    * screening by a barrier, with single or double diffraction (7.4);
    * meteorological correction (Clause 8).

Not covered: the reflections of 7.5, which are image sources to be put in
by the user, and A_misc of Annex A (foliage, industrial sites, housing).
The geometry (distances, heights, path length difference) is given by the
user. The method holds for the conditions and with the accuracy that the
standard states in its Clause 9.

Available functions:

    >>> pytta.iso9613_2.BANDS
    >>> pytta.iso9613_2.table_alpha(temperature, humidity)
    >>> pytta.iso9613_2.divergence(d)
    >>> pytta.iso9613_2.atmospheric(alpha, d)
    >>> pytta.iso9613_2.ground(dp, hs, hr, Gs, Gr, Gm)
    >>> pytta.iso9613_2.ground_alternative(d, hm)
    >>> pytta.iso9613_2.ground_directivity(dp, hs, hr)
    >>> pytta.iso9613_2.path_difference(dss, dsr, d, a, e)
    >>> pytta.iso9613_2.barrier(z, dss, dsr, d, e, Agr)
    >>> pytta.iso9613_2.meteorological(dp, hs, hr, C0)
    >>> pytta.iso9613_2.a_weighted_level(levels)
"""

import numpy as np


__all__ = ['BANDS', 'A_WEIGHTING', 'table_alpha', 'divergence',
           'atmospheric', 'ground', 'ground_alternative',
           'ground_directivity', 'path_difference', 'barrier',
           'meteorological', 'a_weighted_level']

#: Nominal midband frequencies of the eight octave bands, in Hz.
BANDS = np.array([63., 125., 250., 500., 1000., 2000., 4000., 8000.])

#: A-weighting of the eight octave bands, in dB (IEC 61672-1, Table 3).
A_WEIGHTING = np.array([-26.2, -16.1, -8.6, -3.2, 0.0, 1.2, 1.0, -1.1])

# Table 2: atmospheric attenuation coefficient in dB/km, by temperature in
# degrees Celsius and relative humidity in percent.
_TABLE_2 = {
    (10, 70): [0.1, 0.4, 1.0, 1.9, 3.7, 9.7, 32.8, 117.],
    (20, 70): [0.1, 0.3, 1.1, 2.8, 5.0, 9.0, 22.9, 76.6],
    (30, 70): [0.1, 0.3, 1.0, 3.1, 7.4, 12.7, 23.1, 59.3],
    (15, 20): [0.3, 0.6, 1.2, 2.7, 8.2, 28.2, 88.8, 202.],
    (15, 50): [0.1, 0.5, 1.2, 2.2, 4.2, 10.8, 36.2, 129.],
    (15, 80): [0.1, 0.3, 1.1, 2.4, 4.1, 8.3, 23.7, 82.8],
}


def table_alpha(temperature, humidity):
    """
    Atmospheric attenuation coefficient of Table 2, in dB/km, for the
    eight octave bands of `BANDS`.

    The table has six conditions: 10, 20 and 30 degrees Celsius with 70 %
    of relative humidity, and 15 degrees Celsius with 20, 50 and 80 %.
    For any other condition the coefficient comes from ISO 9613-1.
    """
    try:
        return np.array(_TABLE_2[(int(temperature), int(humidity))])
    except KeyError:
        raise ValueError("Table 2 has the conditions %s (temperature in "
                         "degrees Celsius, relative humidity in percent)."
                         % sorted(_TABLE_2)) from None


def divergence(d):
    """
    Geometrical divergence A_div = 20 lg(d / d0) + 11 dB, with d0 = 1 m
    (Equation 7): spherical spreading from a point source, with the
    distance d from source to receiver in metres.
    """
    return 20 * np.log10(np.asarray(d, dtype=float)) + 11


def atmospheric(alpha, d):
    """
    Atmospheric absorption A_atm = alpha d / 1000 (Equation 8), with the
    attenuation coefficient alpha of each band in dB/km and the distance
    d in metres.
    """
    return np.asarray(alpha, dtype=float) * d / 1000


def _region(h, dp, G):
    # Table 3, A_s or A_r for the eight bands.
    reach = 1 - np.exp(-dp / 50)
    a = 1.5 + 3.0 * np.exp(-0.12 * (h - 5)**2) * reach \
        + 5.7 * np.exp(-0.09 * h**2) * (1 - np.exp(-2.8e-6 * dp**2))
    b = 1.5 + 8.6 * np.exp(-0.09 * h**2) * reach
    c = 1.5 + 14.0 * np.exp(-0.46 * h**2) * reach
    d = 1.5 + 5.0 * np.exp(-0.9 * h**2) * reach
    flat = -1.5 * (1 - G)
    return np.array([-1.5, -1.5 + G * a, -1.5 + G * b, -1.5 + G * c,
                     -1.5 + G * d, flat, flat, flat])


def ground(dp, hs, hr, Gs=0., Gr=0., Gm=0.):
    """
    Ground effect A_gr by the general method (7.3.1), for the eight
    octave bands of `BANDS`.

    A_gr = A_s + A_r + A_m (Equation 9), with the expressions of Table 3
    for the source region, the receiver region and the middle region. The
    method is for ground that is about flat, level or with a constant
    slope.

    Parameters (default), (type):
    ------------------------------

        * dp (), (float):
            distance from source to receiver projected on the ground
            plane, in metres;

        * hs, hr (), (float):
            heights of the source and of the receiver above the ground,
            in metres;

        * Gs, Gr, Gm (0.), (float):
            ground factor of the source, receiver and middle regions:
            0 for hard ground, 1 for porous ground, and in between the
            fraction of the region that is porous;

    Return (type):
    --------------

        * Agr (ndarray):
            ground attenuation of each band, in dB. A negative value is
            a gain.
    """
    for G in (Gs, Gr, Gm):
        if not 0 <= G <= 1:
            raise ValueError("A ground factor is from 0 to 1.")
    q = 0. if dp <= 30 * (hs + hr) else 1 - 30 * (hs + hr) / dp
    middle = np.full(8, -3 * q * (1 - Gm))
    middle[0] = -3 * q
    return _region(hs, dp, Gs) + _region(hr, dp, Gr) + middle


def ground_alternative(d, hm):
    """
    Ground effect for A-weighted levels by the alternative method (7.3.2).

    A_gr = 4,8 - (2 hm / d) (17 + 300 / d) >= 0 (Equation 10). The standard
    allows it when only the A-weighted level is of interest, the ground is
    mostly porous and the sound is not a pure tone. With it, the
    directivity correction takes the term of `ground_directivity`.

    Parameters (default), (type):
    ------------------------------

        * d (), (float):
            distance from source to receiver, in metres;

        * hm (), (float):
            mean height of the propagation path above the ground, in
            metres (Figure 3);

    Return (type):
    --------------

        * Agr (float):
            ground attenuation, in dB.
    """
    return max(4.8 - (2 * hm / d) * (17 + 300 / d), 0.)


def ground_directivity(dp, hs, hr):
    """
    Term D_Omega of the directivity correction, in dB, to use with
    `ground_alternative` (Equation 11):
    10 lg(1 + (dp^2 + (hs - hr)^2) / (dp^2 + (hs + hr)^2)).
    """
    return 10 * np.log10(1 + (dp**2 + (hs - hr)**2)
                         / (dp**2 + (hs + hr)**2))


def path_difference(dss, dsr, d, a=0., e=0., blocked=True):
    """
    Path length difference z between the diffracted and the direct sound.

    z = ((dss + dsr + e)^2 + a^2)^(1/2) - d (Equations 16 and 17).

    Parameters (default), (type):
    ------------------------------

        * dss (), (float):
            distance from the source to the first diffraction edge, in
            metres;

        * dsr (), (float):
            distance from the last diffraction edge to the receiver, in
            metres;

        * d (), (float):
            distance from source to receiver, in metres;

        * a (0.), (float):
            component of the distance between source and receiver that
            is parallel to the barrier edge, in metres;

        * e (0.), (float):
            distance between the two edges in double diffraction, in
            metres;

        * blocked (True), (bool):
            False when the line of sight passes above the top edge, in
            which case z takes a negative sign;

    Return (type):
    --------------

        * z (float):
            path length difference, in metres.
    """
    z = np.sqrt((dss + dsr + e)**2 + a**2) - d
    return z if blocked else -z


def barrier(z, dss, dsr, d, e=0., Agr=None, C2=20., lateral=False,
            speedOfSound=340.):
    """
    Attenuation by a barrier A_bar (7.4), for the eight octave bands.

    D_z = 10 lg(3 + (C2 / lambda) C3 z K_met) (Equation 14), limited to
    20 dB in single diffraction and to 25 dB in double diffraction, with

        * C3 = 1 for single diffraction and
          (1 + (5 lambda / e)^2) / (1/3 + (5 lambda / e)^2) for double
          diffraction (Equation 15);
        * K_met = exp(-(1/2000) (dss dsr d / (2 z))^(1/2)) for z > 0 and
          1 for z <= 0 (Equation 18), and 1 for lateral diffraction.

    Over the top edge, A_bar = D_z - A_gr > 0 (Equation 12), with the
    ground attenuation in the absence of the barrier. Around a vertical
    edge, A_bar = D_z > 0 (Equation 13).

    Parameters (default), (type):
    ------------------------------

        * z (), (float):
            path length difference, in metres, from `path_difference`;

        * dss, dsr, d (), (float):
            as in `path_difference`;

        * e (0.), (float):
            distance between the two edges in double diffraction, in
            metres. Zero means single diffraction;

        * Agr (None), (array-like):
            ground attenuation without the barrier, from `ground`. None
            takes it as zero;

        * C2 (20.), (float):
            20 includes the effect of ground reflections. 40 is for
            when they are taken into account with image sources;

        * lateral (False), (bool):
            True for diffraction around a vertical edge;

        * speedOfSound (340.), (float):
            the standard takes the wavelength as 340 m/s over the
            nominal frequency;

    Return (type):
    --------------

        * Abar (ndarray):
            attenuation by the barrier in each band, in dB.
    """
    wavelength = speedOfSound / BANDS
    if e > 0:
        C3 = (1 + (5 * wavelength / e)**2) / (1 / 3 + (5 * wavelength / e)**2)
    else:
        C3 = 1.
    if z > 0 and not lateral:
        Kmet = np.exp(-(1 / 2000) * np.sqrt(dss * dsr * d / (2 * z)))
    else:
        Kmet = 1.
    argument = 3 + (C2 / wavelength) * C3 * z * Kmet
    Dz = 10 * np.log10(np.maximum(argument, 1.))
    Dz = np.minimum(Dz, 25. if e > 0 else 20.)
    if not lateral and Agr is not None:
        Dz = Dz - np.asarray(Agr, dtype=float)
    return np.maximum(Dz, 0.)


def meteorological(dp, hs, hr, C0):
    """
    Meteorological correction C_met of the long-term average level,
    L_AT(LT) = L_AT(DW) - C_met (Equations 6, 21 and 22).

    C_met = 0 for dp <= 10 (hs + hr), and C0 (1 - 10 (hs + hr) / dp)
    beyond that. C0, in dB, depends on the local statistics of wind and
    temperature gradients, and the standard gives no value for it: it is
    for the local authorities to set.
    """
    if dp <= 10 * (hs + hr):
        return 0.
    return C0 * (1 - 10 * (hs + hr) / dp)


def a_weighted_level(levels):
    """
    A-weighted level from the levels of the eight octave bands, and of
    several sources and paths (Equation 5): the energy sum of the band
    levels with the A-weighting of `A_WEIGHTING`.

    Parameters (default), (type):
    ------------------------------

        * levels (), (array-like):
            octave-band levels in dB, (8,) for one contribution or
            (contributions, 8);

    Return (type):
    --------------

        * LAT (float):
            A-weighted sound pressure level, in dB.
    """
    levels = np.atleast_2d(np.asarray(levels, dtype=float))
    if levels.shape[1] != 8:
        raise ValueError("'levels' must hold the eight octave bands from "
                         "63 Hz to 8 kHz.")
    return 10 * np.log10(np.sum(10**(0.1 * (levels + A_WEIGHTING))))
