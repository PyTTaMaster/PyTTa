# -*- coding: utf-8 -*-
"""
Sound strength G of a room, ISO 3382-1:2009, Annex A.2.1.

G tells how loud a room makes a source: the level at a seat over the
level that the same source would give at 10 m in a free field,

    G = L_pE - L_pE,10

with the sound pressure exposure levels of the two impulse responses. It
is the measure of the subjective level of sound of the standard, with a
just noticeable difference of 1 dB.

The second term asks for a calibration of the source, which a room
measurement alone does not give. The standard allows three ways, and each
is a function here:

    * in a free field at a distance d of 3 m or more, averaged around
      the source: L_pE,10 = L_pE,d + 20 lg(d / 10), Equation (A.4);
    * in a reverberation room: L_pE,10 = L_pE + 10 lg(A / S0) - 37,
      with A = 0.16 V / T, Equations (A.5) and (A.6);
    * from the sound power level of the source, with stationary noise:
      G = L_p - L_W + 31, Equation (A.9).

The measurement in the room and the calibration have to be made with the
same source at the same setting and with the same measurement chain, or
with both calibrated in pascals. The frequency bands are those of the
responses given: filter them first for G by octave band.

Available functions:

    >>> pytta.strength.exposure_level(ir)
    >>> pytta.strength.reference_free_field(LpE_d, distance)
    >>> pytta.strength.reference_reverberation_room(LpE, volume, T)
    >>> pytta.strength.strength(LpE, LpE10)
    >>> pytta.strength.strength_from_power(Lp, LW)
    >>> pytta.strength.diffuse_field_strength(volume, T)
"""

import numpy as np


__all__ = ['exposure_level', 'reference_free_field',
           'reference_reverberation_room', 'strength',
           'strength_from_power', 'diffuse_field_strength']


def exposure_level(ir, samplingRate=None, reference=2e-5):
    """
    Sound pressure exposure level of an impulse response, in dB:
    L_pE = 10 lg(integral of p^2 dt / (p0^2 T0)), with T0 = 1 s
    (Equation A.2).

    The integral runs over the response as given. The standard takes it
    from the start of the direct sound to at least the point where the
    decay has fallen 30 dB, so the response should be cut before its
    noise floor.

    Parameters (default), (type):
    ------------------------------

        * ir (), (SignalObj | ImpulsiveResponse | ndarray):
            impulse response. An array holds one channel, or one per
            column;

        * samplingRate (None), (int):
            sampling rate of an array. Not used with a PyTTa object;

        * reference (2e-5), (float):
            reference pressure p0, in the unit of the response. With
            responses that are not calibrated, the levels only mean
            something as differences between responses measured with
            the same chain;

    Return (type):
    --------------

        * LpE (float | ndarray):
            exposure level, one for each channel.
    """
    if hasattr(ir, 'systemSignal'):
        ir = ir.systemSignal
    if hasattr(ir, 'timeSignal'):
        samplingRate = ir.samplingRate
        ir = ir.timeSignal
    if samplingRate is None:
        raise ValueError("An array needs its 'samplingRate'.")
    p = np.array(ir, dtype=float, ndmin=2)
    if p.shape[0] == 1:
        p = p.T
    with np.errstate(divide='ignore'):
        level = 10 * np.log10(np.sum(p**2, axis=0) / samplingRate
                              / reference**2)
    return float(level[0]) if level.size == 1 else level


def reference_free_field(LpE_d, distance, axis=0):
    """
    Reference level L_pE,10 from measurements in a free field at a
    distance d from the source (Equation A.4).

    L_pE,10 = L_pE,d + 20 lg(d / 10), with the energy mean of the levels
    measured around the source, which the standard asks every 12,5
    degrees to average its directivity.

    Parameters (default), (type):
    ------------------------------

        * LpE_d (), (float | array-like):
            exposure level at the distance d, in dB: one value, or one
            for each direction around the source;

        * distance (), (float):
            distance d from the source, in metres, at least 3 m;

        * axis (0), (int):
            axis of the directions;

    Return (type):
    --------------

        * LpE10 (float | ndarray):
            reference level at 10 m, in dB.
    """
    if distance < 3:
        raise ValueError("The standard asks for a distance of at least "
                         "3 m.")
    levels = np.asarray(LpE_d, dtype=float)
    if levels.ndim:
        levels = 10 * np.log10(np.mean(10**(levels / 10), axis=axis))
    return levels + 20 * np.log10(distance / 10)


def reference_reverberation_room(LpE, volume, T):
    """
    Reference level L_pE,10 from a measurement in a reverberation room
    (Equations A.5 and A.6):
    L_pE,10 = L_pE + 10 lg(A / S0) - 37, with A = 0.16 V / T.

    Parameters (default), (type):
    ------------------------------

        * LpE (), (float | array-like):
            spatial-average exposure level in the reverberation room,
            in dB;

        * volume (), (float):
            volume of the reverberation room, in m3;

        * T (), (float | array-like):
            its reverberation time, in seconds;

    Return (type):
    --------------

        * LpE10 (float | ndarray):
            reference level at 10 m, in dB.
    """
    absorption = 0.16 * volume / np.asarray(T, dtype=float)
    return np.asarray(LpE, dtype=float) + 10 * np.log10(absorption) - 37


def strength(LpE, LpE10):
    """
    Sound strength G = L_pE - L_pE,10, in dB (Equation A.1), with the
    exposure level at the measurement point and the reference level of
    the same source at 10 m in a free field.
    """
    return np.asarray(LpE, dtype=float) - np.asarray(LpE10, dtype=float)


def strength_from_power(Lp, LW):
    """
    Sound strength from the level of a stationary omnidirectional
    source of known sound power level: G = L_p - L_W + 31 dB
    (Equation A.9). The sound power level should come from ISO 3741,
    which is in `pytta.iso3741`.
    """
    return np.asarray(Lp, dtype=float) - np.asarray(LW, dtype=float) + 31


def diffuse_field_strength(volume, T):
    """
    Sound strength that a diffuse field would give in a room, in dB:
    G = 10 lg(T / V) + 45.

    It follows from Equations (A.5) and (A.6) for a point far from the
    source: 37 - 10 lg(0.16 V / T). Measured values in real halls are
    lower, and fall with the distance from the source, so it is an
    upper reference and not a prediction.
    """
    return 37 - 10 * np.log10(0.16 * volume / np.asarray(T, dtype=float))
