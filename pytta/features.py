# -*- coding: utf-8 -*-
"""
Features of audio signals for classification and machine learning.

    * the mel scale spaces frequency as pitch is heard: nearly linear
      up to 1 kHz and logarithmic above. A bank of triangular filters
      on that scale turns a spectrum of hundreds of lines into some
      tens of band energies;
    * the mel spectrogram is those energies along time, in dB;
    * the mel-frequency cepstral coefficients (MFCC) are the cosine
      transform of the logarithm of the band energies. The first few
      describe the shape of the spectrum, the timbre, with little
      dependence on the pitch, and the coefficient of order 0 holds the
      level;
    * the spectral flux is how much the spectrum grew from one block to
      the next, summed over frequency. Its peaks are the onsets of
      notes and of syllables.

The mel scale is the one of O'Shaughnessy, m = 2595 lg(1 + f / 700),
used by HTK. Other toolkits use other variants of the scale and of the
filter weights, so the numbers here agree with theirs in shape and not
digit by digit.

Available functions and window:

    >>> pytta.features.hz_to_mel(frequency)
    >>> pytta.features.mel_to_hz(mel)
    >>> pytta.features.mel_filterbank(numFilters, numSamples, samplingRate)
    >>> pytta.features.mel_spectrogram(signal, samplingRate)
    >>> pytta.features.mfcc(signal, samplingRate, numCoefficients)
    >>> pytta.features.onsets(signal, samplingRate)
    >>> pytta.features.FeaturesPanel()
"""

import numpy as np
import scipy.signal as ss
from scipy.fft import dct

from .edu._demo import SIGNALS, SoundDemo


__all__ = ['hz_to_mel', 'mel_to_hz', 'mel_filterbank', 'mel_spectrogram',
           'mfcc', 'onsets', 'FeaturesPanel']


def hz_to_mel(frequency):
    """Mel value of a frequency in Hz: 2595 lg(1 + f / 700)."""
    return 2595. * np.log10(1 + np.asarray(frequency, dtype=float) / 700.)


def mel_to_hz(mel):
    """Frequency in Hz of a mel value."""
    return 700. * (10**(np.asarray(mel, dtype=float) / 2595.) - 1)


def mel_filterbank(numFilters, numSamples, samplingRate, minFreq=0.,
                   maxFreq=None):
    """
    Triangular filters evenly spaced on the mel scale.

    Parameters (default), (type):
    ------------------------------

        * numFilters (), (int):
            number of filters;

        * numSamples (), (int):
            length of the blocks of the spectrum that the filters will
            weight;

        * samplingRate (), (int):
            sampling rate, in Hz;

        * minFreq (0.), (float), maxFreq (None), (float):
            lower edge of the first filter and upper edge of the last,
            in Hz. None takes half the sampling rate;

    Return (type):
    --------------

        * weights (ndarray):
            (filters, numSamples // 2 + 1), each filter with a peak of
            1 at its centre. Between the first and the last centres the
            filters add to 1 at every frequency;

        * centres (ndarray):
            centre frequency of each filter, in Hz.
    """
    maxFreq = samplingRate / 2 if maxFreq is None else maxFreq
    edges = mel_to_hz(np.linspace(hz_to_mel(minFreq), hz_to_mel(maxFreq),
                                  numFilters + 2))
    frequency = np.fft.rfftfreq(numSamples, 1 / samplingRate)
    weights = np.zeros((numFilters, frequency.size))
    for index in range(numFilters):
        low, centre, high = edges[index:index + 3]
        rising = (frequency - low) / (centre - low)
        falling = (high - frequency) / (high - centre)
        weights[index] = np.clip(np.minimum(rising, falling), 0., None)
    return weights, edges[1:-1]


def mel_spectrogram(signal, samplingRate, numFilters=40, numSamples=1024,
                    hop=256, minFreq=0., maxFreq=None):
    """
    Energy in mel bands along time.

    Parameters (default), (type):
    ------------------------------

        * signal (), (array-like):
            signal, one channel;

        * samplingRate (), (int):
            sampling rate, in Hz;

        * numFilters (40), (int):
            number of mel bands;

        * numSamples (1024), (int), hop (256), (int):
            length of each block and step between blocks, in samples;

        * minFreq, maxFreq:
            as in `mel_filterbank`;

    Return (type):
    --------------

        * time (ndarray):
            centre of each block, in seconds;

        * centres (ndarray):
            centre frequency of each band, in Hz;

        * energy (ndarray):
            (bands, blocks), the power spectrum of each block weighted
            by each filter. 10 lg of it is the usual picture.
    """
    signal = np.asarray(signal, dtype=float)
    _, time, spectrum = ss.stft(signal, samplingRate, window='hann',
                                nperseg=numSamples,
                                noverlap=numSamples - hop, boundary=None,
                                padded=False)
    weights, centres = mel_filterbank(numFilters, numSamples, samplingRate,
                                      minFreq, maxFreq)
    return time, centres, weights @ np.abs(spectrum)**2


def mfcc(signal, samplingRate, numCoefficients=13, numFilters=40,
         numSamples=1024, hop=256, minFreq=0., maxFreq=None):
    """
    Mel-frequency cepstral coefficients along time.

    Parameters (default), (type):
    ------------------------------

        * numCoefficients (13), (int):
            coefficients kept, starting at order 0;

        * the others:
            as in `mel_spectrogram`;

    Return (type):
    --------------

        * time (ndarray):
            centre of each block, in seconds;

        * coefficients (ndarray):
            (numCoefficients, blocks): the orthonormal cosine transform
            (DCT-II) of the natural logarithm of the mel band energies.
            A change of gain moves only the coefficient of order 0.
    """
    time, _, energy = mel_spectrogram(signal, samplingRate, numFilters,
                                      numSamples, hop, minFreq, maxFreq)
    floor = np.max(energy) * 1e-12 + 1e-300
    return time, dct(np.log(np.maximum(energy, floor)), type=2, axis=0,
                     norm='ortho')[:numCoefficients]


def onsets(signal, samplingRate, numSamples=1024, hop=256, sensitivity=1.5,
           minInterval=0.05):
    """
    Onsets of a signal, by the spectral flux.

    Parameters (default), (type):
    ------------------------------

        * signal (), (array-like):
            signal, one channel;

        * samplingRate (), (int):
            sampling rate, in Hz;

        * numSamples (1024), (int), hop (256), (int):
            length of each block and step between blocks. The step sets
            how finely an onset is placed in time;

        * sensitivity (1.5), (float):
            a peak of the flux counts when it is above the mean of the
            flux plus this many standard deviations;

        * minInterval (0.05), (float):
            least time between two onsets, in seconds;

    Return (type):
    --------------

        * instants (ndarray):
            time of each onset, in seconds;

        * time (ndarray), flux (ndarray):
            the spectral flux along time, to plot: the sum over
            frequency of the growth of the magnitude from one block to
            the next, with decreases left out.
    """
    signal = np.asarray(signal, dtype=float)
    _, time, spectrum = ss.stft(signal, samplingRate, window='hann',
                                nperseg=numSamples,
                                noverlap=numSamples - hop, boundary=None,
                                padded=False)
    growth = np.diff(np.abs(spectrum), axis=1)
    flux = np.concatenate([[0.], np.sum(np.maximum(growth, 0.), axis=0)])
    peaks, _ = ss.find_peaks(
        flux, height=np.mean(flux) + sensitivity * np.std(flux),
        distance=max(int(minInterval * samplingRate / hop), 1))
    # The spectrum grows most when the middle of the window, where its
    # weight is highest, passes the onset.
    return time[peaks], time, flux


class FeaturesPanel(SoundDemo):
    """
    A short melody of plucked notes and what each feature makes of it:
    the mel spectrogram, the MFCC, and the spectral flux with the
    onsets found.
    """

    title = 'Audio features'
    figureSize = (10.5, 7)
    sliders = (('filters', 'Mel bands', 10., 80., 40., 2.),
               ('tempo', 'Notes per second', 1., 8., 4., 0.5),
               ('noise', 'Noise [dB]', -80., -10., -50., 5.))
    choices = (('feature', 'Feature', ('mel spectrogram', 'MFCC',
                                       'onsets')),
               ('signal', 'Signal', ('melody',) + SIGNALS))
    samplingRate = 16000
    soundDuration = 4.

    def build(self, area):
        grid = area.subgridspec(2, 1, hspace=0.38, height_ratios=(1, 2))
        self.signalAxes = self.figure.add_subplot(grid[0])
        self.featureAxes = self.figure.add_subplot(grid[1])

    def melody(self):
        """The melody of the panel and the true instants of its notes."""
        fs = self.samplingRate
        time = np.arange(2 * fs) / fs
        starts = np.arange(0.1, 1.9, 1 / self.values['tempo'])
        notes = 220. * 2**(np.array([0, 4, 7, 12, 7, 4, 0, 5, 9, 12, 9, 5,
                                     0, 4, 7, 12])[:starts.size] / 12.)
        signal = np.zeros(time.size)
        for start, note in zip(starts, notes):
            local = time - start
            on = local >= 0
            signal[on] += np.exp(-local[on] / 0.15) * sum(
                np.sin(2 * np.pi * note * k * local[on]) / k
                for k in (1, 2, 3, 4))
        rng = np.random.default_rng(0)
        return signal + 10**(self.values['noise'] / 20) \
            * rng.standard_normal(time.size), starts

    def signal(self):
        """The signal of the panel: its melody, with the instants of
        its notes, or another test signal or a file, without them."""
        if self.values['signal'] == 'melody':
            return self.melody()
        return self.source(self.samplingRate), np.zeros(0)

    def draw(self):
        fs = self.samplingRate
        signal, starts = self.signal()
        self.signalAxes.clear()
        self.signalAxes.plot(np.arange(signal.size) / fs, signal,
                             color='0.35', linewidth=0.6)
        self.signalAxes.set_xlabel('Time [s]')
        self.signalAxes.set_ylabel('Amplitude')
        axes = self.featureAxes
        axes.clear()
        kind = self.values['feature']
        filters = int(self.values['filters'])
        if kind == 'mel spectrogram':
            time, centres, energy = mel_spectrogram(signal, fs, filters)
            self.result = energy
            level = 10 * np.log10(np.maximum(energy, np.max(energy) * 1e-8))
            axes.pcolormesh(time, centres, level, shading='auto',
                            cmap='magma')
            axes.set_yscale('log')
            axes.set_ylabel('Frequency [Hz]')
        elif kind == 'MFCC':
            time, self.result = mfcc(signal, fs, 13, filters)
            axes.pcolormesh(time, np.arange(1, 13), self.result[1:],
                            shading='auto', cmap='coolwarm')
            axes.set_ylabel('Coefficient')
        else:
            self.result, time, flux = onsets(signal, fs)
            axes.plot(time, flux, color='C0')
            for instant in self.result:
                axes.axvline(instant, color='C3', linestyle='--',
                             linewidth=0.8)
            axes.set_ylabel('Spectral flux')
        axes.set_xlabel('Time [s]')
        self.starts = starts

    def sound(self):
        return 0.3 * self.signal()[0], self.samplingRate
