# -*- coding: utf-8 -*-
"""
Transforms that look at a signal in other ways than the Fourier spectrum.

    * Walsh-Hadamard: the signal as a sum of square waves in place of
      sines. Each Walsh function takes only the values +1 and -1 and is
      ordered by its sequency, half the number of sign changes, which
      plays the part of frequency. It needs only additions, and is the
      natural basis of signals made of steps;
    * cepstrum: the spectrum of the logarithm of the spectrum. What is
      periodic along frequency, such as the harmonics of a voice or the
      ripple that an echo leaves in a spectrum, becomes one peak at the
      period of the voice or at the delay of the echo, on an axis of
      time called quefrency;
    * Hilbert: the analytic signal, whose magnitude is the envelope and
      whose phase gives the instantaneous frequency. It separates how
      strong a narrowband signal is from how fast it oscillates;
    * wavelet: a bank of short waves of constant shape, wide in time at
      low frequencies and narrow at high ones, which follows sounds that
      change.

`TransformsPanel` shows them side by side on test signals.

The cepstrum and the envelope also exist in #80 and #96 of this
repository, as methods for `SignalObj`; here they are plain functions on
arrays, with the other transforms.

Available functions and window:

    >>> pytta.transforms.walsh_hadamard(x)
    >>> pytta.transforms.sequency(numSamples)
    >>> pytta.transforms.cepstrum(x, samplingRate)
    >>> pytta.transforms.analytic_signal(x)
    >>> pytta.transforms.envelope(x)
    >>> pytta.transforms.instantaneous_frequency(x, samplingRate)
    >>> pytta.transforms.wavelet(x, samplingRate, frequencies)
    >>> pytta.transforms.TransformsPanel()
"""

import numpy as np
import scipy.signal as ss

from .edu._demo import SoundDemo


__all__ = ['walsh_hadamard', 'sequency', 'cepstrum', 'analytic_signal',
           'envelope', 'instantaneous_frequency', 'wavelet',
           'TransformsPanel']


def sequency(numSamples):
    """
    Number of sign changes of each row of the Hadamard matrix in its
    natural order, for a length that is a power of 2. The sequency is
    half of it, rounded up.
    """
    if numSamples < 1 or numSamples & (numSamples - 1):
        raise ValueError("The length has to be a power of 2.")
    bits = int(np.log2(numSamples))
    changes = np.zeros(numSamples, dtype=int)
    for index in range(numSamples):
        # Bit-reversed Gray code: the row of the natural order that has
        # this number of sign changes is found the other way around.
        gray = index ^ (index >> 1)
        row = int(format(gray, '0%db' % bits)[::-1], 2) if bits else 0
        changes[row] = index
    return changes


def walsh_hadamard(x, ordered=True, axis=0):
    """
    Fast Walsh-Hadamard transform.

    Parameters (default), (type):
    ------------------------------

        * x (), (array-like):
            signal, with a length that is a power of 2 along `axis`;

        * ordered (True), (bool):
            True gives the coefficients by rising number of sign
            changes of their Walsh function (sequency order), which
            reads as a spectrum. False gives the natural order of the
            Hadamard matrix;

        * axis (0), (int):
            axis of the transform;

    Return (type):
    --------------

        * coefficients (ndarray):
            transform, divided by the length, so that a Walsh function
            of amplitude 1 gives one coefficient of 1. The transform of
            the coefficients, times the length, gives the signal back.
    """
    y = np.moveaxis(np.array(x, dtype=float), axis, 0)
    size = y.shape[0]
    if size < 1 or size & (size - 1):
        raise ValueError("The length has to be a power of 2.")
    step = 1
    while step < size:
        y = y.reshape((size // (2 * step), 2, step) + y.shape[1:])
        y = np.stack([y[:, 0] + y[:, 1], y[:, 0] - y[:, 1]], axis=1)
        y = y.reshape((size,) + y.shape[3:])
        step *= 2
    y = y / size
    if ordered:
        y = y[np.argsort(sequency(size))]
    return np.moveaxis(y, 0, axis)


def cepstrum(x, samplingRate, numSamples=None):
    """
    Real cepstrum: the inverse transform of the logarithm of the
    magnitude spectrum.

    Parameters (default), (type):
    ------------------------------

        * x (), (array-like):
            signal, one channel;

        * samplingRate (), (int):
            sampling rate, in Hz;

        * numSamples (None), (int):
            length of the transform. None takes the length of the
            signal;

    Return (type):
    --------------

        * quefrency (ndarray):
            time axis of the cepstrum, in seconds, its first half;

        * c (ndarray):
            cepstrum. A peak at a quefrency q says that the spectrum
            has a ripple of period 1 / q Hz: a pitch of 1 / q, or an
            echo delayed by q.
    """
    x = np.asarray(x, dtype=float)
    size = numSamples or x.size
    magnitude = np.abs(np.fft.rfft(x, size))
    floor = np.max(magnitude) * 1e-10
    c = np.fft.irfft(np.log(np.maximum(magnitude, floor)), size)
    half = size // 2
    return np.arange(half) / samplingRate, c[:half]


def analytic_signal(x):
    """
    Analytic signal x + j H{x}, with the Hilbert transform H: the signal
    with its negative frequencies removed.
    """
    return ss.hilbert(np.asarray(x, dtype=float))


def envelope(x):
    """Envelope of a signal, the magnitude of its analytic signal. It
    is meaningful for a narrowband signal, a carrier with a slow change
    of amplitude."""
    return np.abs(analytic_signal(x))


def instantaneous_frequency(x, samplingRate):
    """
    Instantaneous frequency of a narrowband signal, in Hz: the rate of
    change of the phase of its analytic signal over 2 pi. It has one
    value less than the signal, each between two samples.
    """
    phase = np.unwrap(np.angle(analytic_signal(x)))
    return np.diff(phase) * samplingRate / (2 * np.pi)


def wavelet(x, samplingRate, frequencies, cycles=6.):
    """
    Continuous wavelet transform with the Morlet wavelet, a sine under a
    Gaussian window that holds the same number of cycles at every
    frequency.

    Parameters (default), (type):
    ------------------------------

        * x (), (array-like):
            signal, one channel;

        * samplingRate (), (int):
            sampling rate, in Hz;

        * frequencies (), (array-like):
            centre frequencies of the wavelets, in Hz;

        * cycles (6.), (float):
            number of cycles within the window, as 2 pi times its
            standard deviation in periods. More cycles give a finer
            frequency and a coarser time;

    Return (type):
    --------------

        * W (ndarray):
            complex transform, (frequencies, samples). The magnitude of
            a sine of amplitude 1 at a centre frequency is 1.
    """
    x = np.asarray(x, dtype=float)
    spectrum = np.fft.fft(x)
    f = np.fft.fftfreq(x.size, 1 / samplingRate)
    rows = []
    for centre in np.atleast_1d(np.asarray(frequencies, dtype=float)):
        # Gaussian in frequency, on the positive side only.
        width = centre / cycles
        window = 2 * np.exp(-0.5 * ((f - centre) / width)**2) * (f > 0)
        rows.append(np.fft.ifft(spectrum * window))
    return np.array(rows)


class TransformsPanel(SoundDemo):
    """
    A test signal on top and one transform of it below, to see what
    each transform brings out: the envelope and the frequency of a
    modulated tone, the delay of an echo, the steps of a square wave,
    the sweep of a chirp.
    """

    title = 'Transforms'
    figureSize = (10.5, 7)
    sliders = (('frequency', 'Frequency [Hz]', 50., 1000., 200., 10.),
               ('delay', 'Echo delay or modulation period [ms]', 2., 60.,
                20., 1.))
    choices = (('signal', 'Signal', ('modulated tone', 'tone with echo',
                                     'square wave', 'chirp', 'file')),
               ('transform', 'Transform', ('Hilbert', 'cepstrum',
                                           'Walsh-Hadamard', 'wavelet',
                                           'Fourier')))
    samplingRate = 8192
    numSamples = 4096

    def build(self, area):
        grid = area.subgridspec(2, 1, hspace=0.38)
        self.signalAxes = self.figure.add_subplot(grid[0])
        self.transformAxes = self.figure.add_subplot(grid[1])

    def signal(self):
        """The test signal of the panel, from its controls."""
        fs, size = self.samplingRate, self.numSamples
        time = np.arange(size) / fs
        f0 = self.values['frequency']
        period = self.values['delay'] / 1000.
        kind = self.values['signal']
        if kind == 'file':
            # The first half second of the file that was loaded, at the
            # sampling rate of the panel; without one, the tone.
            samples = self.loaded(fs)
            if samples is not None:
                piece = np.zeros(size)
                piece[:min(size, samples.size)] = samples[:size]
                peak = np.max(np.abs(piece))
                return piece / peak if peak > 0 else piece
            kind = 'modulated tone'
        if kind == 'modulated tone':
            return (1 + 0.6 * np.sin(2 * np.pi * time / period)) \
                * np.sin(2 * np.pi * f0 * time)
        if kind == 'tone with echo':
            rng = np.random.default_rng(0)
            burst = rng.standard_normal(size) * np.exp(-time / 0.05)
            delayed = np.zeros(size)
            shift = int(round(period * fs))
            delayed[shift:] = burst[:size - shift]
            return burst + 0.6 * delayed
        if kind == 'square wave':
            # A whole number of periods, so that it is one Walsh
            # function when the period is a power of 2 in samples.
            samples = 2**int(round(np.log2(fs / f0)))
            return np.where((np.arange(size) % samples) < samples // 2,
                            1., -1.)
        return ss.chirp(time, f0, time[-1], 4 * f0)

    def draw(self):
        fs = self.samplingRate
        x = self.signal()
        time = 1000 * np.arange(x.size) / fs
        top, bottom = self.signalAxes, self.transformAxes
        top.clear()
        bottom.clear()
        top.plot(time, x, color='0.35', linewidth=0.8, label='signal')
        kind = self.values['transform']
        self.result = None
        if kind == 'Hilbert':
            self.result = envelope(x)
            top.plot(time, self.result, color='C3', label='envelope')
            bottom.plot(time[1:], instantaneous_frequency(x, fs),
                        color='C0')
            bottom.set_ylim(0, fs / 2)
            bottom.set_xlabel('Time [ms]')
            bottom.set_ylabel('Instantaneous frequency [Hz]')
        elif kind == 'cepstrum':
            quefrency, c = cepstrum(x, fs)
            self.result = c
            keep = (quefrency > 0.001) & (quefrency < 0.08)
            bottom.plot(1000 * quefrency[keep], c[keep], color='C0')
            bottom.set_xlabel('Quefrency [ms]')
            bottom.set_ylabel('Cepstrum')
        elif kind == 'Walsh-Hadamard':
            self.result = walsh_hadamard(x)
            bottom.plot(np.arange(x.size), np.abs(self.result), color='C0')
            bottom.set_xscale('symlog', linthresh=8)
            bottom.set_xlabel('Sign changes of the Walsh function')
            bottom.set_ylabel('Magnitude')
        elif kind == 'wavelet':
            frequencies = np.geomspace(40., 3500., 60)
            self.result = np.abs(wavelet(x, fs, frequencies))
            bottom.pcolormesh(time, frequencies, self.result,
                              shading='auto', cmap='magma')
            bottom.set_yscale('log')
            bottom.set_xlabel('Time [ms]')
            bottom.set_ylabel('Frequency [Hz]')
        else:
            self.result = 2 * np.abs(np.fft.rfft(x)) / x.size
            bottom.plot(np.fft.rfftfreq(x.size, 1 / fs), self.result,
                        color='C0')
            bottom.set_xlabel('Frequency [Hz]')
            bottom.set_ylabel('Magnitude')
        top.set_xlabel('Time [ms]')
        top.set_ylabel('Amplitude')
        top.set_xlim(0, 150)
        top.legend(loc='upper right', fontsize=8)

    def sound(self):
        return 0.5 * self.signal(), self.samplingRate
