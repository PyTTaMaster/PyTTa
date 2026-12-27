# -*- coding: utf-8 -*-
"""
Decay of an impulse response over time and frequency.

Two displays used with loudspeakers and rooms to see resonances, which a
frequency response alone hides:

    * the cumulative spectral decay, CSD: the spectrum of what is left of
      the impulse response after each instant. It is the response of the
      system after a sine at each frequency is switched off (Fincham,
      1985; Bunton and Small, 1982). The time axis is in seconds, so the
      low frequencies, whose periods are long, always look slower;
    * the burst decay: the envelope of the impulse response in bands of
      constant relative width, with the time axis in periods of each
      frequency (Keele, 1995). A resonance of a given quality factor
      decays in the same number of periods at any frequency, so the
      display compares resonances across the spectrum.

Both are defined here by their formulas, in the docstrings of the
functions. The papers were not at hand, so details such as the shape of
the window may differ from other programs.

References:

    * J. D. Bunton, R. H. Small, "Cumulative spectra, tone bursts and
      apodization", J. Audio Eng. Soc. 30 (6), 386-395, 1982.
    * L. R. Fincham, "Refinements in the impulse testing of loudspeakers",
      J. Audio Eng. Soc. 33 (3), 133-140, 1985.
    * D. B. Keele, "Time-frequency display of electroacoustic data using
      cycle-octave wavelet transforms", 99th AES Convention, 1995.

Available functions:

    >>> pytta.waterfall.cumulative_spectral_decay(ir)
    >>> pytta.waterfall.burst_decay(ir)
    >>> pytta.waterfall.plot_decay(frequencies, axis, level)
"""

import numpy as np


__all__ = ['cumulative_spectral_decay', 'burst_decay', 'plot_decay']


def _response(ir, samplingRate):
    if hasattr(ir, 'systemSignal'):
        ir = ir.systemSignal
    if hasattr(ir, 'timeSignal'):
        samplingRate = ir.samplingRate
        ir = ir.timeSignal
    if samplingRate is None:
        raise ValueError("An array needs its 'samplingRate'.")
    h = np.squeeze(np.asarray(ir, dtype=float))
    if h.ndim != 1:
        raise ValueError("The impulse response must have one channel.")
    return h, samplingRate


def cumulative_spectral_decay(ir, samplingRate=None, timeSpan=0.005,
                              numSlices=50, riseTime=0.0002, length=None):
    """
    Cumulative spectral decay of an impulse response.

    The slice k is the spectrum of h(t) w_k(t), where the window w_k is
    zero before t_k, rises as a half cosine during `riseTime`, stays at
    one, and falls as a half cosine in the last tenth of the analysed
    length. The instants t_k go from the start of the response to
    `timeSpan`. The levels are in dB re the highest value of the first
    slice.

    The rise softens the cut at t_k, which otherwise spreads over the
    whole spectrum. The analysed length sets the lowest frequency that
    means something, about one over what is left of it after t_k.

    Parameters (default), (type):
    ------------------------------

        * ir (), (SignalObj | ImpulsiveResponse | ndarray):
            impulse response with one channel, starting at the arrival
            of the direct sound;

        * samplingRate (None), (int):
            sampling rate of an array. Not used with a PyTTa object;

        * timeSpan (0.005), (float):
            instant of the last slice, in seconds;

        * numSlices (50), (int):
            number of slices;

        * riseTime (0.0002), (float):
            rise time of the window, in seconds;

        * length (None), (float):
            analysed length of the response, in seconds. None takes the
            whole response;

    Return (type):
    --------------

        * frequencies (ndarray):
            frequencies, in Hz;

        * times (ndarray):
            instant t_k of each slice, in seconds;

        * level (ndarray):
            level in dB, (frequencies, slices).
    """
    h, samplingRate = _response(ir, samplingRate)
    if length is not None:
        h = h[:int(round(length * samplingRate))]
    numSamples = h.size
    if timeSpan * samplingRate >= numSamples:
        raise ValueError("'timeSpan' must be shorter than the response.")
    index = np.arange(numSamples)
    numRise = max(int(round(riseTime * samplingRate)), 1)
    numFall = max(numSamples // 10, 1)
    fall = np.ones(numSamples)
    fall[-numFall:] = 0.5 + 0.5 * np.cos(np.pi * (np.arange(numFall) + 1)
                                         / numFall)
    times = np.linspace(0, timeSpan, int(numSlices))
    spectra = np.empty((numSamples // 2 + 1, times.size))
    for k, start in enumerate(np.round(times * samplingRate).astype(int)):
        rise = np.clip((index - start) / numRise, 0, 1)
        window = (0.5 - 0.5 * np.cos(np.pi * rise)) * fall
        spectra[:, k] = np.abs(np.fft.rfft(h * window))
    with np.errstate(divide='ignore'):
        level = 20 * np.log10(spectra / np.max(spectra[:, 0]))
    return np.fft.rfftfreq(numSamples, 1 / samplingRate), times, level


def burst_decay(ir, samplingRate=None, frequencies=None, numPeriods=30,
                bandwidth=1 / 3, pointsPerPeriod=4):
    """
    Burst decay of an impulse response, with the time in periods.

    For each frequency f the response is convolved with the wavelet
    exp(j 2 pi f t) exp(-t^2 / (2 s^2)), whose spectrum is a Gaussian
    around f with a width, at half its height, of `bandwidth` octaves:
    s = 1 / (2 pi s_f), with s_f = f (2^(b/2) - 2^(-b/2)) / (2 (2 ln 2)^(1/2)).
    The magnitude of the result is the envelope of the band, and it is
    read at instants n / f, for n periods after the start of the
    response. The levels are in dB re the highest value.

    A resonance with time constant tau at the frequency f0 decays
    8.69 / (tau f0) dB per period. The wavelet itself lasts for a number
    of periods that grows as the band narrows (about 4 periods for a
    third of an octave), and a decay faster than the wavelet shows the
    wavelet.

    Parameters (default), (type):
    ------------------------------

        * ir (), (SignalObj | ImpulsiveResponse | ndarray):
            impulse response with one channel, starting at the arrival
            of the direct sound;

        * samplingRate (None), (int):
            sampling rate of an array. Not used with a PyTTa object;

        * frequencies (None), (array-like):
            frequencies of analysis, in Hz. None takes 24 per octave
            from 200 Hz to 20 kHz, below 0.45 of the sampling rate;

        * numPeriods (30), (float):
            length of the period axis;

        * bandwidth (1/3), (float):
            width of each band at half the height of its spectrum, in
            octaves;

        * pointsPerPeriod (4), (int):
            points of the period axis in each period;

    Return (type):
    --------------

        * frequencies (ndarray):
            frequencies of analysis, in Hz;

        * periods (ndarray):
            period axis;

        * level (ndarray):
            level in dB, (frequencies, periods).
    """
    h, samplingRate = _response(ir, samplingRate)
    if frequencies is None:
        top = min(20000., 0.45 * samplingRate)
        frequencies = 200. * 2**(np.arange(int(24 * np.log2(top / 200.)) + 1)
                                 / 24)
    frequencies = np.atleast_1d(np.asarray(frequencies, dtype=float))
    if np.any(frequencies <= 0) or np.any(frequencies >= samplingRate / 2):
        raise ValueError("The frequencies must be between 0 and half the "
                         "sampling rate.")
    periods = np.arange(int(numPeriods * pointsPerPeriod) + 1) \
        / pointsPerPeriod
    relative = (2**(bandwidth / 2) - 2**(-bandwidth / 2)) \
        / (2 * np.sqrt(2 * np.log(2)))
    time = np.arange(h.size) / samplingRate
    envelope = np.empty((frequencies.size, periods.size))
    for k, f in enumerate(frequencies):
        sigma = 1 / (2 * np.pi * relative * f)
        for n, instant in enumerate(periods / f):
            wavelet = np.exp(-2j * np.pi * f * (time - instant)) \
                * np.exp(-(time - instant)**2 / (2 * sigma**2))
            envelope[k, n] = np.abs(np.sum(h * wavelet))
        # The same wavelet has more energy at low frequencies, where it
        # is longer: the sum is taken per unit of its length.
        envelope[k] *= f
    with np.errstate(divide='ignore'):
        level = 20 * np.log10(envelope / np.max(envelope))
    return frequencies, periods, level


def plot_decay(frequencies, axis, level, dynamicRange=40., axisLabel=None,
               ax=None):
    """
    Plot a cumulative spectral decay or a burst decay as a colour map,
    with the frequency on a logarithmic axis.

    Parameters (default), (type):
    ------------------------------

        * frequencies, axis, level:
            what `cumulative_spectral_decay` or `burst_decay` returns;

        * dynamicRange (40.), (float):
            range of the colours below 0 dB, in dB;

        * axisLabel (None), (str):
            label of the vertical axis. None writes 'Time [ms]' when the
            axis is shorter than 1, taking it as seconds, and
            'Periods' otherwise;

        * ax (None), (matplotlib Axes):
            axes to draw on. None creates a figure;

    Return (type):
    --------------

        * ax (matplotlib Axes):
            the axes with the plot.
    """
    import matplotlib.pyplot as plt
    frequencies, axis = np.asarray(frequencies), np.asarray(axis)
    inSeconds = axis[-1] < 1
    if axisLabel is None:
        axisLabel = 'Time [ms]' if inSeconds else 'Periods'
    if ax is None:
        _, ax = plt.subplots()
    positive = frequencies > 0
    mesh = ax.pcolormesh(frequencies[positive],
                         axis * 1000 if inSeconds else axis,
                         np.asarray(level)[positive].T, shading='nearest',
                         vmin=-dynamicRange, vmax=0)
    ax.set_xscale('log')
    ax.set_xlabel('Frequency [Hz]')
    ax.set_ylabel(axisLabel)
    ax.figure.colorbar(mesh, ax=ax, label='Level [dB]')
    return ax
