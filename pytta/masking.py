# -*- coding: utf-8 -*-
"""
Masking of a tone by noise or by another tone, with the power spectrum
model and the rounded-exponential auditory filter.

The power spectrum model says that a listener detects a tone through the
auditory filter centred on it, and that the tone is just heard when its
power is a fixed fraction K of the noise power that passes through that
filter:

    P_s = K integral of W(f) N(f) df

With white noise of spectrum level N0 this is the critical ratio:
the threshold is N0 + 10 lg(ERB) + 10 lg(K). K is about 0.4, -4 dB, at
most frequencies, and varies somewhat with frequency and from one
listener to another.

The shape of the filter comes from thresholds measured in noise with a
spectral notch around the tone, and is well described by the
rounded-exponential function of Patterson,

    W(g) = (1 + p g) exp(-p g),   g = |f - fc| / fc

whose equivalent rectangular bandwidth is 4 fc / p. Here p is set so
that this is the ERB of Glasberg and Moore, from `pytta.gammatone.erb`.

What is left out: the filter here is symmetric and does not change with
level. The real one gets wider on its low-frequency side as the level
rises, which is the upward spread of masking: a loud low tone masks high
frequencies more than this model says. Masking in time, before and after
the masker, is not covered either.

References:

    * B. C. J. Moore, "An introduction to the psychology of hearing",
      6th ed., chapter 3 (power spectrum model, critical ratio, K);
    * R. D. Patterson, B. C. J. Moore, "Auditory filters and excitation
      patterns as representations of frequency resolution", in
      "Frequency selectivity in hearing", Academic Press, 1986 (roex).
      Read here in a secondary source.

Available functions:

    >>> pytta.masking.roex(frequency, centre)
    >>> pytta.masking.critical_ratio_threshold(spectrumLevel, frequency)
    >>> pytta.masking.masked_threshold(frequency, noiseFrequency,
    ...                                noiseSpectrumLevel)
    >>> pytta.masking.notched_noise_threshold(notch, spectrumLevel, centre)
    >>> pytta.masking.masking_pattern(maskerFrequency, maskerLevel,
    ...                               frequency)
"""

import numpy as np

from .gammatone import erb


__all__ = ['roex', 'critical_ratio_threshold', 'masked_threshold',
           'notched_noise_threshold', 'masking_pattern']

#: Detection efficiency of the power spectrum model, about -4 dB.
K = 0.4


def _slope(centre):
    return 4 * centre / erb(centre)


def roex(frequency, centre, p=None):
    """
    Power response of the rounded-exponential auditory filter,
    W(g) = (1 + p g) exp(-p g), with g = |f - fc| / fc.

    Parameters (default), (type):
    ------------------------------

        * frequency (), (array-like):
            frequencies, in Hz;

        * centre (), (float):
            centre frequency fc of the filter, in Hz;

        * p (None), (float):
            slope of the filter. None takes 4 fc / ERB(fc), which gives
            the filter the equivalent rectangular bandwidth of
            Glasberg and Moore, about 30 at 1 kHz;

    Return (type):
    --------------

        * W (ndarray):
            power response, 1 at the centre.
    """
    if p is None:
        p = _slope(centre)
    g = np.abs(np.asarray(frequency, dtype=float) - centre) / centre
    return (1 + p * g) * np.exp(-p * g)


def critical_ratio_threshold(spectrumLevel, frequency, efficiency=K):
    """
    Threshold of a tone in white noise, in dB:
    N0 + 10 lg(ERB(f)) + 10 lg(K), with the spectrum level N0 of the
    noise in dB re 20 uPa in a band of 1 Hz.
    """
    return np.asarray(spectrumLevel, dtype=float) \
        + 10 * np.log10(erb(frequency)) + 10 * np.log10(efficiency)


def masked_threshold(frequency, noiseFrequency, noiseSpectrumLevel,
                     efficiency=K):
    """
    Threshold of a tone in a noise of any spectrum, by the power
    spectrum model: the noise power through the auditory filter centred
    on the tone, times K.

    Parameters (default), (type):
    ------------------------------

        * frequency (), (float | array-like):
            frequency of the tone, in Hz;

        * noiseFrequency (), (array-like):
            frequencies at which the noise spectrum is given, in Hz,
            rising, and fine against the width of the filter;

        * noiseSpectrumLevel (), (array-like):
            spectrum level of the noise at those frequencies, in dB in
            a band of 1 Hz;

        * efficiency (0.4), (float):
            K of the listener;

    Return (type):
    --------------

        * threshold (ndarray):
            level of the tone at its threshold, in dB, one for each
            frequency asked.
    """
    noiseFrequency = np.asarray(noiseFrequency, dtype=float)
    density = 10**(np.asarray(noiseSpectrumLevel, dtype=float) / 10)
    thresholds = []
    for tone in np.atleast_1d(np.asarray(frequency, dtype=float)):
        through = np.trapz(roex(noiseFrequency, tone) * density,
                           noiseFrequency)
        with np.errstate(divide='ignore'):
            thresholds.append(10 * np.log10(efficiency * through))
    return np.array(thresholds)


def notched_noise_threshold(notch, spectrumLevel, centre, efficiency=K,
                            noiseWidth=0.8, p=None):
    """
    Threshold of a tone in noise with a spectral notch around it, the
    experiment from which the shape of the auditory filter is derived.

    The noise has two bands, from fc (1 - noiseWidth) to fc (1 - notch)
    and from fc (1 + notch) to fc (1 + noiseWidth). The integral of the
    roex filter over them has a closed form:

        P_s = 2 K N0 fc [-(2 + p g) exp(-p g) / p] from notch to
        noiseWidth

    Parameters (default), (type):
    ------------------------------

        * notch (), (float | array-like):
            half width of the notch over the centre frequency, g;

        * spectrumLevel (), (float):
            spectrum level N0 of the noise, in dB in a band of 1 Hz;

        * centre (), (float):
            frequency of the tone, in Hz;

        * efficiency (0.4), (float):
            K of the listener;

        * noiseWidth (0.8), (float):
            outer limit of the noise bands over the centre frequency;

        * p (None), (float):
            slope of the filter, as in `roex`;

    Return (type):
    --------------

        * threshold (ndarray):
            level of the tone at its threshold, in dB.
    """
    if p is None:
        p = _slope(centre)
    g = np.asarray(notch, dtype=float)

    def primitive(x):
        return -(2 + p * x) * np.exp(-p * x) / p

    through = 2 * 10**(spectrumLevel / 10) * centre \
        * (primitive(noiseWidth) - primitive(g))
    return 10 * np.log10(efficiency * through)


def masking_pattern(maskerFrequency, maskerLevel, frequency,
                    efficiency=K):
    """
    Threshold of a probe tone in the presence of a masker tone, along
    frequency: the masker level, less the attenuation of the auditory
    filter centred on the probe at the frequency of the masker, plus
    10 lg(K).

    It is symmetric on a scale of frequency over the centre frequency,
    and its shape does not change with the level, which the real
    pattern does (see the note at the top). Near the masker the real
    threshold is also disturbed by beats, which the model does not
    have.

    Parameters (default), (type):
    ------------------------------

        * maskerFrequency (), (float):
            frequency of the masker, in Hz;

        * maskerLevel (), (float):
            level of the masker, in dB;

        * frequency (), (array-like):
            frequencies of the probe, in Hz;

        * efficiency (0.4), (float):
            K of the listener;

    Return (type):
    --------------

        * threshold (ndarray):
            masked threshold of the probe at each frequency, in dB. The
            audible threshold is the larger of this and the threshold
            in quiet, e.g. of `pytta.hearing.threshold`.
    """
    frequency = np.atleast_1d(np.asarray(frequency, dtype=float))
    attenuation = np.array([roex(maskerFrequency, probe)
                            for probe in frequency])
    with np.errstate(divide='ignore'):
        return maskerLevel + 10 * np.log10(attenuation) \
            + 10 * np.log10(efficiency)
