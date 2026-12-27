# -*- coding: utf-8 -*-
"""
Compression and level linearity of a system measured at several levels.

A linear system gives out 1 dB more for each 1 dB more at its input. A
loudspeaker, an amplifier or a microphone near its limits gives less: its
gain falls as the level rises, which is called compression. It is seen by
measuring the response at a series of input levels and comparing the
gains, band by band or frequency by frequency:

    * the compression at each level, the fall of the gain from its value
      at a low level taken as reference;
    * the compression point, the input level at which the gain has fallen
      by a given amount, 1 dB by custom;
    * the level linearity, the departure of each output level from the
      straight line of slope 1 through the reference;
    * the thermal compression, the fall of the output level over time
      with a steady input, as a voice coil heats.

The functions take levels in dB, e.g. the magnitudes of the frequency
responses measured with the same sweep at each level, or band levels. They
are definitions in common use and follow no single standard.

Available functions:

    >>> pytta.compression.gain_compression(inputLevels, outputLevels)
    >>> pytta.compression.compression_point(inputLevels, outputLevels, drop)
    >>> pytta.compression.level_linearity(inputLevels, outputLevels)
    >>> pytta.compression.thermal_compression(levels)
"""

import numpy as np


__all__ = ['gain_compression', 'compression_point', 'level_linearity',
           'thermal_compression']


def _levels(inputLevels, outputLevels):
    inputLevels = np.asarray(inputLevels, dtype=float)
    outputLevels = np.asarray(outputLevels, dtype=float)
    if inputLevels.ndim != 1 or inputLevels.size < 2 \
            or np.any(np.diff(inputLevels) <= 0):
        raise ValueError("'inputLevels' holds at least two levels in "
                         "rising order.")
    if outputLevels.shape[0] != inputLevels.size:
        raise ValueError("'outputLevels' needs one row for each input "
                         "level.")
    return inputLevels, outputLevels


def gain_compression(inputLevels, outputLevels, reference=0):
    """
    Compression of the gain at each input level, in dB.

    The gain at a level is the output level minus the input level. The
    compression is the gain at the reference level minus the gain at each
    level: zero for a linear system and positive where the gain has
    fallen. A negative value is an expansion.

    Parameters (default), (type):
    ------------------------------

        * inputLevels (), (array-like):
            input levels of the series, in dB, in rising order;

        * outputLevels (), (array-like):
            output level at each input level, in dB: one value per
            level, or one row per level with a column for each
            frequency or band;

        * reference (0), (int):
            index of the level taken as linear, the lowest by default.
            It has to be high enough above the noise;

    Return (type):
    --------------

        * compression (ndarray):
            compression in dB, with the shape of `outputLevels`.
    """
    inputLevels, outputLevels = _levels(inputLevels, outputLevels)
    gain = outputLevels - inputLevels.reshape((-1,) + (1,)
                                              * (outputLevels.ndim - 1))
    return gain[reference] - gain


def compression_point(inputLevels, outputLevels, drop=1., reference=0):
    """
    Input level at which the gain has fallen by `drop` dB.

    It is found by linear interpolation between the two levels of the
    series where the compression crosses `drop` for the first time, so
    the levels have to be close enough around it.

    Parameters (default), (type):
    ------------------------------

        * inputLevels, outputLevels, reference:
            as in `gain_compression`;

        * drop (1.), (float):
            fall of the gain that defines the point, in dB;

    Return (type):
    --------------

        * level (float | ndarray):
            input level of the compression point, in dB, one for each
            column of `outputLevels`. nan where the compression does not
            reach `drop` within the series.
    """
    inputLevels, _ = _levels(inputLevels, outputLevels)
    compression = gain_compression(inputLevels, outputLevels, reference)
    flat = compression.reshape(inputLevels.size, -1)
    point = np.full(flat.shape[1], np.nan)
    for column in range(flat.shape[1]):
        above = np.flatnonzero(flat[:, column] >= drop)
        above = above[above > reference]
        if above.size == 0:
            continue
        k = above[0]
        c0, c1 = flat[k - 1, column], flat[k, column]
        point[column] = inputLevels[k - 1] + (drop - c0) / (c1 - c0) \
            * (inputLevels[k] - inputLevels[k - 1])
    return float(point[0]) if compression.ndim == 1 \
        else point.reshape(compression.shape[1:])


def level_linearity(inputLevels, outputLevels, reference=0):
    """
    Level linearity error at each input level, in dB: the output level
    minus what a linear system with the gain of the reference level
    would give. It is the compression with the sign changed, the form in
    which the level linearity of measuring instruments is stated.

    The arguments and the shape of the result are those of
    `gain_compression`.
    """
    return -gain_compression(inputLevels, outputLevels, reference)


def thermal_compression(levels, axis=0):
    """
    Fall of the output level over time with a steady input, in dB: the
    first level minus each level after it. For a loudspeaker driven with
    noise at constant voltage it shows the heating of the voice coil.

    Parameters (default), (type):
    ------------------------------

        * levels (), (array-like):
            output levels measured one after the other, in dB, e.g.
            (instants, bands);

        * axis (0), (int):
            axis of the instants;

    Return (type):
    --------------

        * compression (ndarray):
            fall from the first level, in dB, with the shape of
            `levels`.
    """
    levels = np.asarray(levels, dtype=float)
    return np.take(levels, [0], axis=axis) - levels
