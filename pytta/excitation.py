# -*- coding: utf-8 -*-
"""
Excitation signals with a prescribed spectrum and a controlled crest
factor.

The crest factor of a signal, its peak over its rms value, decides how
much power a test signal puts into a system before it clips, and how much
it heats a loudspeaker for a given peak. Two signals are built here:

    * a multitone whose components have the phases of Schroeder (1970),
      which give a low crest factor for any amplitudes: with a flat
      spectrum it stays near 5 dB, against 9 to 11 dB with random phases;
    * a noise with a spectrum given in bands and a crest factor brought
      down to a target by clipping and filtering again, the way the
      noises that simulate programme material are made for power tests
      of loudspeakers and amplifiers.

The weighting curve of the simulated programme signal of IEC 60268-1 is
not included, because the text of that standard was not at hand: the
spectrum is an argument of `shaped_noise`, to be filled from the table of
the standard that applies.

Reference:

    * M. R. Schroeder, "Synthesis of low-peak-factor signals and binary
      sequences with low autocorrelation", IEEE Trans. Inf. Theory 16 (1),
      85-89, 1970.

Available functions:

    >>> pytta.excitation.crest_factor(signal)
    >>> pytta.excitation.schroeder_phases(power)
    >>> pytta.excitation.low_crest_multitone(frequencies, amplitudes)
    >>> pytta.excitation.shaped_noise(bands, levels, crestFactor)
"""

import numpy as np

from pytta.classes import SignalObj


__all__ = ['crest_factor', 'schroeder_phases', 'low_crest_multitone',
           'shaped_noise']


def _signal_obj(signalType, time, samplingRate, comment):
    # The first argument is a string on purpose. SignalObj inspects the first
    # local variable of the calling frame, which may not be an array.
    return SignalObj(signalArray=time, domain='time',
                     samplingRate=samplingRate, signalType=signalType,
                     comment=comment)


def crest_factor(signal):
    """
    Crest factor of each channel, in dB: 20 lg(peak / rms). A sine has
    3.01 dB, and Gaussian noise 12 dB or more, growing with its length.
    """
    x = signal.timeSignal if hasattr(signal, 'timeSignal') else signal
    x = np.array(x, dtype=float, ndmin=2)
    if x.shape[0] == 1:
        x = x.T
    crest = 20 * np.log10(np.max(np.abs(x), axis=0)
                          / np.sqrt(np.mean(x**2, axis=0)))
    return float(crest[0]) if crest.size == 1 else crest


def schroeder_phases(power):
    """
    Phases of the components of a multitone for a low crest factor.

    Schroeder (1970): phi_n = -2 pi sum_{l=1}^{n-1} (n - l) p_l, where
    p_l is the power of the component l as a fraction of the total. For
    N components of equal power it is phi_n = -pi n (n - 1) / N.

    Parameters (default), (type):
    ------------------------------

        * power (), (array-like):
            power of each component, in any unit, in order of frequency;

    Return (type):
    --------------

        * phases (ndarray):
            phase of each component, in radians.
    """
    p = np.asarray(power, dtype=float)
    if p.ndim != 1 or np.any(p < 0) or np.sum(p) == 0:
        raise ValueError("'power' holds the power of each component.")
    p = p / np.sum(p)
    # sum_{l<n} (n - l) p_l is the running sum of the running sum of p.
    return -2 * np.pi * np.r_[0., np.cumsum(np.cumsum(p))[:-1]]


def low_crest_multitone(frequencies, amplitudes=None, duration=1.,
                        samplingRate=44100):
    """
    Multitone with the phases of Schroeder.

    Each frequency is moved to the nearest whole number of periods in
    the duration, so the signal can be repeated without a step and each
    component falls on one line of the FFT.

    Parameters (default), (type):
    ------------------------------

        * frequencies (), (array-like):
            frequencies of the components, in Hz, in rising order. The
            phases are those of components equally spaced in frequency:
            with another spacing the crest factor is higher;

        * amplitudes (None), (array-like):
            amplitude of each component. None gives them all 1;

        * duration (1.), (float):
            duration, in seconds;

        * samplingRate (44100), (int):
            sampling rate, in Hz;

    Return (type):
    --------------

        * signal (SignalObj):
            the multitone, with one channel.
    """
    frequencies = np.asarray(frequencies, dtype=float)
    if amplitudes is None:
        amplitudes = np.ones(frequencies.size)
    amplitudes = np.asarray(amplitudes, dtype=float)
    if frequencies.ndim != 1 or frequencies.shape != amplitudes.shape:
        raise ValueError("One amplitude is needed for each frequency.")
    if np.any(np.diff(frequencies) <= 0) or frequencies[0] <= 0 \
            or frequencies[-1] >= samplingRate / 2:
        raise ValueError("The frequencies must rise, from above zero to "
                         "below half the sampling rate.")
    numSamples = int(round(duration * samplingRate))
    lines = np.round(frequencies * numSamples / samplingRate)
    time = np.arange(numSamples) / samplingRate
    phases = schroeder_phases(amplitudes**2)
    tones = np.zeros(numSamples)
    for line, amplitude, phase in zip(lines, amplitudes, phases):
        tones += amplitude * np.cos(2 * np.pi * line * samplingRate
                                    / numSamples * time + phase)
    return _signal_obj('power', tones, samplingRate,
                       'Multitone with Schroeder phases, %d components'
                       % frequencies.size)


def _shape(spectrum, freq, bands, levels):
    # Sets the magnitude of a spectrum to the levels given at the band
    # frequencies, interpolated in dB over the logarithm of the frequency,
    # and to nothing outside the bands.
    gain = np.zeros(freq.size)
    inside = (freq >= bands[0]) & (freq <= bands[-1])
    target = 10**(np.interp(np.log(freq[inside]), np.log(bands), levels)
                  / 20)
    gain[inside] = target / np.maximum(np.abs(spectrum[inside]), 1e-300)
    return spectrum * gain


def shaped_noise(bands, levels, crestFactor=None, duration=5.,
                 samplingRate=44100, seed=None, numIterations=50):
    """
    Noise with a prescribed spectrum and, if asked, a limited crest
    factor.

    The spectrum of a Gaussian noise is set to the levels given, and the
    signal is scaled to an rms value of 1. To bring the crest factor
    down, the signal is clipped at the target and its spectrum is set
    again, which raises the peaks a little, and the two steps are
    repeated until the crest factor is within 0.1 dB of the target or
    `numIterations` is reached. The result is no longer Gaussian.

    Parameters (default), (type):
    ------------------------------

        * bands (), (array-like):
            frequencies where the spectrum is given, in Hz, in rising
            order, e.g. the centres of the one-third octave bands. The
            noise has nothing outside them;

        * levels (), (array-like):
            level of the power spectral density at each frequency, in
            dB re any reference. Equal levels give white noise, and
            -3 dB per octave gives pink noise;

        * crestFactor (None), (float):
            target crest factor, in dB. None leaves the noise Gaussian;

        * duration (5.), (float):
            duration, in seconds;

        * samplingRate (44100), (int):
            sampling rate, in Hz;

        * seed (None), (int):
            seed of the random generator, for a repeatable signal;

        * numIterations (50), (int):
            most repetitions of clipping and shaping;

    Return (type):
    --------------

        * signal (SignalObj):
            the noise, with one channel and an rms value of 1.
    """
    bands = np.asarray(bands, dtype=float)
    levels = np.asarray(levels, dtype=float)
    if bands.ndim != 1 or bands.shape != levels.shape or bands.size < 2 \
            or np.any(np.diff(bands) <= 0) or bands[0] <= 0:
        raise ValueError("'bands' rises from above zero, with one level "
                         "for each.")
    if bands[-1] > samplingRate / 2:
        raise ValueError("A band is above half the sampling rate.")
    if crestFactor is not None and crestFactor < 3.5:
        raise ValueError("A crest factor below 3.5 dB is not reached by "
                         "this method.")
    numSamples = int(round(duration * samplingRate))
    freq = np.fft.rfftfreq(numSamples, 1 / samplingRate)
    rng = np.random.default_rng(seed)

    def shaped(x):
        x = np.fft.irfft(_shape(np.fft.rfft(x), freq, bands, levels),
                         numSamples)
        return x / np.sqrt(np.mean(x**2))

    noise = shaped(rng.standard_normal(numSamples))
    if crestFactor is not None:
        limit = 10**(crestFactor / 20)
        for _ in range(int(numIterations)):
            if crest_factor(noise) <= crestFactor + 0.1:
                break
            # Clipping a little under the target leaves room for the
            # peaks that the shaping brings back.
            noise = shaped(np.clip(noise, -0.9 * limit, 0.9 * limit))
    return _signal_obj('power', noise, samplingRate,
                       'Shaped noise, crest factor %.1f dB'
                       % crest_factor(noise))
