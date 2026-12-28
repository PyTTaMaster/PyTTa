# -*- coding: utf-8 -*-
"""
Gammatone filterbank, a model of the frequency analysis of the cochlea.

The ear analyses sound with filters whose width grows with frequency.
Their width is given by the equivalent rectangular bandwidth of Glasberg
and Moore,

    ERB(f) = 24.7 + 0.108 f        [Hz]

and their shape is well described by the gammatone filter of order 4,
whose impulse response is

    g(t) = t^(n-1) exp(-2 pi b t) cos(2 pi f t),   b = 1.019 ERB(f)

The filters are spaced evenly on the ERB-rate scale,
E(f) = 21.4 lg(0.00437 f + 1), on which one unit is one filter width.
The output of the bank is the starting point of models of loudness,
masking, pitch and speech intelligibility, and its level per band, the
excitation pattern, shows a sound as the ear receives it.

Here the filters are applied as their sampled impulse responses, scaled
to unit gain at the centre frequency. It is the direct form of the
definition and is slower than a recursive design.

Reference:

    * D. Wang, G. J. Brown (eds.), "Computational auditory scene
      analysis: principles, algorithms, and applications", Wiley, 2006,
      section 1.3.1, Equations (1.2) to (1.5);
    * B. R. Glasberg, B. C. J. Moore, "Derivation of auditory filter
      shapes from notched-noise data", Hearing Research 47, 1990.

Available functions:

    >>> pytta.gammatone.erb(frequency)
    >>> pytta.gammatone.erb_number(frequency)
    >>> pytta.gammatone.erb_number_to_frequency(number)
    >>> pytta.gammatone.centre_frequencies(minFreq, maxFreq, density)
    >>> pytta.gammatone.impulse_response(centre, samplingRate)
    >>> pytta.gammatone.filterbank(signal, samplingRate)
    >>> pytta.gammatone.excitation_pattern(signal, samplingRate)
"""

import numpy as np
import scipy.signal as ss


__all__ = ['erb', 'erb_number', 'erb_number_to_frequency',
           'centre_frequencies', 'impulse_response', 'filterbank',
           'excitation_pattern']


def erb(frequency):
    """Equivalent rectangular bandwidth of the auditory filter centred
    at a frequency, both in Hz: 24.7 + 0.108 f."""
    return 24.7 + 0.108 * np.asarray(frequency, dtype=float)


def erb_number(frequency):
    """ERB-rate of a frequency in Hz: 21.4 lg(0.00437 f + 1). One unit
    is the width of one auditory filter."""
    return 21.4 * np.log10(0.00437 * np.asarray(frequency, dtype=float) + 1)


def erb_number_to_frequency(number):
    """Frequency in Hz of a value on the ERB-rate scale."""
    return (10**(np.asarray(number, dtype=float) / 21.4) - 1) / 0.00437


def centre_frequencies(minFreq=80., maxFreq=8000., density=1.):
    """
    Centre frequencies evenly spaced on the ERB-rate scale.

    Parameters (default), (type):
    ------------------------------

        * minFreq (80.), (float):
            lowest centre frequency, in Hz;

        * maxFreq (8000.), (float):
            highest frequency allowed, in Hz;

        * density (1.), (float):
            filters per ERB. 1 puts neighbours one filter width apart,
            where they cross near -4 dB;

    Return (type):
    --------------

        * frequency (ndarray):
            centre frequencies, in Hz, starting at `minFreq`.
    """
    low, high = erb_number(minFreq), erb_number(maxFreq)
    count = int(np.floor((high - low) * density + 1e-9)) + 1
    return erb_number_to_frequency(low + np.arange(count) / density)


def impulse_response(centre, samplingRate, order=4, bandwidthFactor=1.019):
    """
    Impulse response of the gammatone filter at a centre frequency,
    sampled and scaled to unit gain at that frequency.

    Parameters (default), (type):
    ------------------------------

        * centre (), (float):
            centre frequency, in Hz;

        * samplingRate (), (int):
            sampling rate, in Hz;

        * order (4), (int):
            order n of the filter;

        * bandwidthFactor (1.019), (float):
            b over the ERB. With 1.019 a filter of order 4 has the
            equivalent rectangular bandwidth of the auditory filter;

    Return (type):
    --------------

        * g (ndarray):
            impulse response, long enough for its envelope to fall
            below -100 dB of its peak.
    """
    if centre >= samplingRate / 2:
        raise ValueError("The centre frequency has to be below half the "
                         "sampling rate.")
    b = bandwidthFactor * erb(centre)
    time = np.arange(int(np.ceil(30 / (2 * np.pi * b) * samplingRate))) \
        / samplingRate
    g = time**(order - 1) * np.exp(-2 * np.pi * b * time) \
        * np.cos(2 * np.pi * centre * time)
    gain = np.abs(np.sum(g * np.exp(-2j * np.pi * centre * time)))
    return g / gain


def _channel(signal, samplingRate):
    if hasattr(signal, 'timeSignal'):
        samplingRate = signal.samplingRate
        signal = signal.timeSignal
    x = np.squeeze(np.asarray(signal, dtype=float))
    if x.ndim != 1:
        raise ValueError("The signal must have one channel.")
    if samplingRate is None:
        raise ValueError("An array needs its 'samplingRate'.")
    return x, samplingRate


def filterbank(signal, samplingRate=None, minFreq=80., maxFreq=8000.,
               density=1., order=4):
    """
    Pass a signal through a bank of gammatone filters.

    Parameters (default), (type):
    ------------------------------

        * signal (), (SignalObj | ndarray):
            signal, one channel;

        * samplingRate (None), (int):
            sampling rate of an array. Not used with SignalObj;

        * minFreq (80.), (float), maxFreq (8000.), (float):
            range of the centre frequencies, in Hz. `maxFreq` is cut
            at 0.45 times the sampling rate;

        * density (1.), (float):
            filters per ERB;

        * order (4), (int):
            order of the filters;

    Return (type):
    --------------

        * frequency (ndarray):
            centre frequencies, in Hz;

        * bands (ndarray):
            output of each filter, (samples, filters), with the length
            of the signal. Each filter delays its band by the rise of
            its impulse response, longer at low frequencies; the bands
            are not aligned in time.
    """
    x, samplingRate = _channel(signal, samplingRate)
    frequency = centre_frequencies(minFreq,
                                   min(maxFreq, 0.45 * samplingRate),
                                   density)
    bands = np.empty((x.size, frequency.size))
    for index, centre in enumerate(frequency):
        g = impulse_response(centre, samplingRate, order)
        bands[:, index] = ss.fftconvolve(x, g)[:x.size]
    return frequency, bands


def excitation_pattern(signal, samplingRate=None, minFreq=80.,
                       maxFreq=8000., density=1., reference=2e-5):
    """
    Level at the output of each gammatone filter, in dB: a simple
    excitation pattern, the spectrum of a sound with the frequency
    resolution of the ear.

    It leaves out what a loudness model adds to it: the transmission
    of the outer and middle ear, and the widening of the filters with
    level.

    Parameters (default), (type):
    ------------------------------

        * signal, samplingRate, minFreq, maxFreq, density:
            as in `filterbank`;

        * reference (2e-5), (float):
            reference of the level, in the unit of the signal;

    Return (type):
    --------------

        * frequency (ndarray):
            centre frequencies, in Hz;

        * level (ndarray):
            rms level of each band, in dB.
    """
    frequency, bands = filterbank(signal, samplingRate, minFreq, maxFreq,
                                  density)
    with np.errstate(divide='ignore'):
        level = 10 * np.log10(np.mean(bands**2, axis=0) / reference**2)
    return frequency, level
