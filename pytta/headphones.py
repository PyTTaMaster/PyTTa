# -*- coding: utf-8 -*-
"""
Calibration and equalization of headphones for listening tests.

A listening test over headphones needs two things from them: a known
level, and a known frequency response. Both come from a measurement on an
ear simulator or on a head and torso simulator, which is outside this
module; what is here is what is done with the measured data.

    * the sensitivity ties the voltage at the headphone to the sound
      pressure level, and converts between the two ways in which makers
      give it, dB at 1 mW and dB at 1 V;
    * a headphone does not sit twice in the same way, and its response
      above a few kilohertz changes with each placement. The response to
      equalize is the average over several placements, and the spread
      among them says how far a correction can be trusted;
    * the correction is the difference to a target, with a limit to its
      boost: a narrow notch of one placement is not filled, since on the
      next placement it is elsewhere and the boost becomes a peak;
    * the correction becomes a minimum-phase filter, short and without
      pre-ringing.

The target is given by the user: flat for a response measured as the
difference to a reference, or a diffuse-field or other curve. No target
curve is built in.

Available functions:

    >>> pytta.headphones.sensitivity(level, voltage)
    >>> pytta.headphones.voltage_for_level(level, sensitivity)
    >>> pytta.headphones.per_milliwatt_to_per_volt(sensitivity, impedance)
    >>> pytta.headphones.average_response(levels)
    >>> pytta.headphones.equalization(frequency, level)
    >>> pytta.headphones.equalization_filter(frequency, gain, samplingRate)
"""

import numpy as np


__all__ = ['sensitivity', 'voltage_for_level', 'per_milliwatt_to_per_volt',
           'average_response', 'equalization', 'equalization_filter']


def sensitivity(level, voltage):
    """
    Sensitivity of a headphone, in dB SPL at 1 V rms, from a level
    measured in dB SPL with a given rms voltage at its terminals:
    L - 20 lg(V).
    """
    return np.asarray(level, dtype=float) \
        - 20 * np.log10(np.asarray(voltage, dtype=float))


def voltage_for_level(level, sensitivity):
    """
    Voltage, in V rms, that gives a wanted level in dB SPL with a
    headphone of a given sensitivity in dB SPL at 1 V.
    """
    return 10**((np.asarray(level, dtype=float)
                 - np.asarray(sensitivity, dtype=float)) / 20)


def per_milliwatt_to_per_volt(sensitivity, impedance):
    """
    Sensitivity in dB SPL at 1 V from the sensitivity in dB SPL at 1 mW
    and the impedance in ohm: 1 mW into Z is (0.001 Z)^(1/2) volt, so
    the sensitivity at 1 V is 10 lg(1000 / Z) higher. The impedance of a
    headphone changes with frequency; the nominal one gives a nominal
    result.
    """
    return np.asarray(sensitivity, dtype=float) \
        + 10 * np.log10(1000. / np.asarray(impedance, dtype=float))


def average_response(levels, axis=0):
    """
    Response of a headphone averaged over several placements.

    Parameters (default), (type):
    ------------------------------

        * levels (), (array-like):
            magnitude responses in dB, (placements, frequencies);

        * axis (0), (int):
            axis of the placements;

    Return (type):
    --------------

        * mean (ndarray):
            energy average of the placements at each frequency, in dB;

        * deviation (ndarray):
            standard deviation of the levels among the placements, in
            dB. Where it is large, typically above some kilohertz, the
            response is not a property of the headphone alone and an
            equalization does not hold from one placement to the next.
    """
    levels = np.asarray(levels, dtype=float)
    if levels.shape[axis] < 2:
        raise ValueError("At least two placements are needed.")
    mean = 10 * np.log10(np.mean(10**(levels / 10), axis=axis))
    return mean, np.std(levels, axis=axis, ddof=1)


def equalization(frequency, level, target=0., maxBoost=6., maxCut=20.,
                 band=(20., 16000.), referenceFrequency=1000.):
    """
    Gain that takes a measured response to a target, with limits.

    Parameters (default), (type):
    ------------------------------

        * frequency (), (array-like):
            frequencies of the response, in Hz;

        * level (), (array-like):
            measured response, in dB, e.g. from `average_response`,
            smoothed as the user sees fit;

        * target (0.), (float | array-like):
            wanted response at the same frequencies, in dB;

        * maxBoost (6.), (float):
            largest gain, in dB. It keeps notches from being filled;

        * maxCut (20.), (float):
            largest attenuation, in dB;

        * band (20., 16000.), (tuple):
            frequency range of the correction, in Hz. Outside it the
            gain is held at its value at the edge;

        * referenceFrequency (1000.), (float):
            frequency at which the gain is 0 dB before the limits, so
            that the correction shapes the response and leaves the
            level to the calibration. None keeps the difference as it
            is;

    Return (type):
    --------------

        * gain (ndarray):
            gain at each frequency, in dB.
    """
    frequency = np.asarray(frequency, dtype=float)
    gain = np.asarray(target, dtype=float) - np.asarray(level, dtype=float)
    gain = np.broadcast_to(gain, frequency.shape).copy()
    if referenceFrequency is not None:
        gain -= np.interp(referenceFrequency, frequency, gain)
    inside = (frequency >= band[0]) & (frequency <= band[1])
    if not np.any(inside):
        raise ValueError("No frequency of the response is inside 'band'.")
    first, last = np.flatnonzero(inside)[[0, -1]]
    gain[:first] = gain[first]
    gain[last + 1:] = gain[last]
    return np.clip(gain, -maxCut, maxBoost)


def equalization_filter(frequency, gain, samplingRate, numTaps=1024):
    """
    Minimum-phase FIR filter with a given gain along frequency.

    The gain is interpolated on a logarithmic frequency axis and the
    minimum phase is taken from the real cepstrum of the magnitude. A
    minimum-phase filter has its energy at the start, so it adds no
    pre-ringing and the least delay.

    Parameters (default), (type):
    ------------------------------

        * frequency (), (array-like):
            frequencies of the gain, in Hz, rising and above zero;

        * gain (), (array-like):
            gain at those frequencies, in dB, e.g. from `equalization`;

        * samplingRate (), (int):
            sampling rate of the filter, in Hz;

        * numTaps (1024), (int):
            length of the filter. It sets the lowest frequency at which
            the gain can change quickly, about 2 samplingRate / numTaps;

    Return (type):
    --------------

        * taps (ndarray):
            impulse response of the filter, to convolve with the signal
            sent to the headphone.
    """
    frequency = np.asarray(frequency, dtype=float)
    gain = np.asarray(gain, dtype=float)
    size = 8 * int(2**np.ceil(np.log2(numTaps)))
    grid = np.fft.rfftfreq(size, 1 / samplingRate)
    wanted = np.interp(np.log(np.maximum(grid, frequency[0])),
                       np.log(frequency), gain)
    cepstrum = np.fft.irfft(wanted / 20 * np.log(10), size)
    folded = np.zeros(size)
    folded[0] = cepstrum[0]
    folded[1:size // 2] = 2 * cepstrum[1:size // 2]
    folded[size // 2] = cepstrum[size // 2]
    taps = np.fft.irfft(np.exp(np.fft.rfft(folded)), size)[:numTaps].copy()
    # A short fade at the end, where a minimum-phase response is small.
    fade = numTaps // 8
    taps[-fade:] *= np.cos(np.linspace(0, np.pi / 2, fade))**2
    return taps
