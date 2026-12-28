# -*- coding: utf-8 -*-
"""
Sound power level in anechoic and hemi-anechoic rooms, ISO 3745.

The precision method: the sound pressure level is measured on a sphere
around the source in an anechoic room, or on a hemisphere over the
reflecting floor of a hemi-anechoic room, and

    L_W = L_pf + 10 lg(S / S0) + C1 + C2

where L_pf is the level averaged over the surface of area S, already
corrected for background noise at each microphone, and C1 and C2 take the
result to the reference meteorological conditions, 23 degrees Celsius and
101.325 kPa.

It differs from the engineering method of `pytta.iso3744` in three
things: the background correction is made at each microphone and starts
20 dB above the noise, there is no environmental correction K2, because
the room is qualified as a free field, and the meteorological corrections
are part of the result.

The clauses and equations were read in ISO 3745:2003, the second edition.
The third edition, of 2012, was not at hand in full. The positions of the
microphones, the qualification of the room and the traverses are in the
standard and are not checked here.

Available functions:

    >>> pytta.iso3745.sphere_area(radius)
    >>> pytta.iso3745.hemisphere_area(radius)
    >>> pytta.iso3745.background_correction(Lp, Lbackground)
    >>> pytta.iso3745.surface_level(levels, areas)
    >>> pytta.iso3745.meteorological_corrections(pressure, temperature)
    >>> pytta.iso3745.sound_power_level(levels, background, radius)
"""

import numpy as np


__all__ = ['sphere_area', 'hemisphere_area', 'background_correction',
           'surface_level', 'meteorological_corrections',
           'sound_power_level']

#: Reference barometric pressure, in pascals.
B0 = 1.01325e5


def sphere_area(radius):
    """Area S1 = 4 pi r^2 of the test sphere of an anechoic room, in
    m2, for a radius in metres."""
    return 4 * np.pi * radius**2


def hemisphere_area(radius):
    """Area S2 = 2 pi r^2 of the test hemisphere of a hemi-anechoic
    room, in m2, for a radius in metres."""
    return 2 * np.pi * radius**2


def background_correction(Lp, Lbackground):
    """
    Correction K1i for background noise at each microphone position
    (ISO 3745:2003, 8.6).

    With the difference dL between the level with the source in
    operation and the level of the background noise alone:

        * above 20 dB, no correction;
        * from 10 dB to 20 dB, K1i = -10 lg(1 - 10^(-0,1 dL)),
          Equation (8);
        * below 10 dB, the correction is limited to 0,5 dB, and the
          result is an upper limit for the sound power level of the
          source, which the report has to state.

    Parameters (default), (type):
    ------------------------------

        * Lp (), (array-like):
            levels with the source in operation, in dB, e.g.
            (positions, bands);

        * Lbackground (), (array-like):
            levels of the background noise at the same positions and
            bands, in dB;

    Return (type):
    --------------

        * K1 (ndarray):
            correction to subtract from each level, in dB;

        * upperLimit (ndarray of bool):
            True where the background noise is less than 10 dB below.
    """
    difference = np.asarray(Lp, dtype=float) \
        - np.asarray(Lbackground, dtype=float)
    K1 = np.zeros(difference.shape)
    correct = (difference >= 10) & (difference <= 20)
    K1[correct] = -10 * np.log10(1 - 10**(-0.1 * difference[correct]))
    K1[difference < 10] = 0.5
    return K1, difference < 10


def surface_level(levels, areas=None, axis=0):
    """
    Surface sound pressure level: the energy average of the levels at
    the microphone positions (Equation 3), weighted by the partial area
    of the surface that each position stands for when they are not
    equal.

    Parameters (default), (type):
    ------------------------------

        * levels (), (array-like):
            levels corrected for background noise, in dB, e.g.
            (positions, bands);

        * areas (None), (array-like):
            partial area associated with each position, in any unit.
            None takes them as equal;

        * axis (0), (int):
            axis of the positions;

    Return (type):
    --------------

        * Lpf (ndarray):
            surface sound pressure level of each band, in dB.
    """
    levels = np.asarray(levels, dtype=float)
    energy = 10**(0.1 * levels)
    if areas is None:
        return 10 * np.log10(np.mean(energy, axis=axis))
    areas = np.asarray(areas, dtype=float)
    if areas.shape != (levels.shape[axis],):
        raise ValueError("One partial area is needed for each position.")
    weights = areas / np.sum(areas)
    return 10 * np.log10(np.tensordot(weights, np.moveaxis(energy, axis, 0),
                                      axes=1))


def meteorological_corrections(pressure=B0, temperature=23.):
    """
    Corrections C1 and C2 to the reference meteorological conditions
    (Equations 14 and 15).

    C1 = -10 lg((B / B0) (313,15 / (273,15 + theta))^(1/2)) and
    C2 = -15 lg((B / B0) (296,15 / (273,15 + theta))). Equation (15)
    holds from 15 to 30 degrees Celsius.

    Parameters (default), (type):
    ------------------------------

        * pressure (101325.), (float):
            barometric pressure B during the measurement, in pascals;

        * temperature (23.), (float):
            air temperature theta during the measurement, in degrees
            Celsius;

    Return (type):
    --------------

        * C1 (float):
            in dB. At the reference conditions it is -0,12 dB, because
            its own reference is 40 degrees Celsius;

        * C2 (float):
            in dB, zero at the reference conditions.
    """
    kelvin = 273.15 + temperature
    ratio = pressure / B0
    C1 = -10 * np.log10(ratio * np.sqrt(313.15 / kelvin))
    C2 = -15 * np.log10(ratio * (296.15 / kelvin))
    return float(C1), float(C2)


def sound_power_level(levels, background, radius, room='hemi-anechoic',
                      pressure=B0, temperature=23., areas=None):
    """
    Sound power level by ISO 3745:2003, from the levels at the
    microphone positions.

    Parameters (default), (type):
    ------------------------------

        * levels (), (array-like):
            sound pressure levels with the source in operation, in dB,
            (positions, bands);

        * background (), (array-like):
            levels of the background noise at the same positions and
            bands, in dB;

        * radius (), (float):
            radius of the test sphere or hemisphere, in metres;

        * room ('hemi-anechoic'), (str):
            'anechoic', with the sphere of Equation (13), or
            'hemi-anechoic', with the hemisphere of Equation (16);

        * pressure (101325.), (float):
            barometric pressure during the measurement, in pascals;

        * temperature (23.), (float):
            air temperature during the measurement, in degrees Celsius;

        * areas (None), (array-like):
            partial area associated with each position, when they are
            not equal;

    Return (type):
    --------------

        * result (dict):

            - 'LW': sound power level of each band at the reference
              conditions, in dB re 1 pW;
            - 'Lpf': surface sound pressure level;
            - 'K1': correction applied at each position and band;
            - 'C1', 'C2': the meteorological corrections;
            - 'upperLimit': True for the bands where the background
              noise is less than 10 dB below the level at some
              position, whose result is an upper limit.
    """
    if room == 'anechoic':
        area = sphere_area(radius)
    elif room == 'hemi-anechoic':
        area = hemisphere_area(radius)
    else:
        raise ValueError("'room' is 'anechoic' or 'hemi-anechoic'.")
    if not 15 <= temperature <= 30:
        raise ValueError("The correction C2 of ISO 3745:2003 holds from 15 "
                         "to 30 degrees Celsius.")
    levels = np.atleast_2d(np.asarray(levels, dtype=float))
    K1, limited = background_correction(levels, background)
    Lpf = surface_level(levels - K1, areas)
    C1, C2 = meteorological_corrections(pressure, temperature)
    return {'LW': Lpf + 10 * np.log10(area) + C1 + C2, 'Lpf': Lpf, 'K1': K1,
            'C1': C1, 'C2': C2, 'upperLimit': np.any(limited, axis=0)}
