# -*- coding: utf-8 -*-
"""
Sampling, quantization, windows and convolution, to see and to hear.

Four results of signal processing that every acoustic measurement depends
on, each as a function and as a window with sliders:

    * sampling: a tone above half the sampling rate comes back as a tone
      of another frequency, the alias, |f - fs round(f / fs)|;
    * quantization: with b bits a full-scale sine has a signal-to-noise
      ratio of 6.02 b + 1.76 dB, and dither turns the distortion of a
      small signal into steady noise;
    * windows: a tone that does not fit a whole number of periods in the
      analysed block leaks to every line of its spectrum, and each window
      trades the height of that leakage against the width of the peak;
    * convolution: each output sample is the area under the product of
      the input and the flipped and shifted impulse response.

Available functions and windows:

    >>> pytta.edu.signals.alias_frequency(frequency, samplingRate)
    >>> pytta.edu.signals.quantize(signal, bits, dither)
    >>> pytta.edu.signals.quantization_snr(bits)
    >>> pytta.edu.signals.window_spectrum(window, numSamples, offset)
    >>> pytta.edu.signals.convolution_step(x, h, shift)
    >>> pytta.edu.signals.SamplingDemo()
    >>> pytta.edu.signals.QuantizationDemo()
    >>> pytta.edu.signals.WindowDemo()
    >>> pytta.edu.signals.ConvolutionDemo()
"""

import numpy as np
import scipy.signal as ss

from ._demo import Demo


__all__ = ['alias_frequency', 'quantize', 'quantization_snr',
           'window_spectrum', 'convolution_step', 'SamplingDemo',
           'QuantizationDemo', 'WindowDemo', 'ConvolutionDemo']

WINDOWS = ('boxcar', 'hann', 'hamming', 'blackman', 'flattop')


def alias_frequency(frequency, samplingRate):
    """
    Frequency at which a sampled tone appears, in Hz: the distance from
    its frequency to the nearest multiple of the sampling rate. Below
    half the sampling rate it is the frequency itself.
    """
    frequency = np.asarray(frequency, dtype=float)
    return np.abs(frequency - samplingRate * np.round(frequency
                                                      / samplingRate))


def quantize(signal, bits, dither=False, seed=None):
    """
    Round a signal to the steps of a converter of `bits` bits with a
    full scale of -1 to 1.

    Parameters (default), (type):
    ------------------------------

        * signal (), (array-like):
            samples, within -1 and 1;

        * bits (), (int):
            number of bits. The step is 2 / 2^bits;

        * dither (False), (bool):
            add noise with a triangular distribution two steps wide
            before rounding, which makes the error independent of the
            signal at the cost of 4.8 dB more noise;

        * seed (None), (int):
            seed of the random generator of the dither;

    Return (type):
    --------------

        * quantized (ndarray):
            the signal on the steps of the converter.
    """
    x = np.asarray(signal, dtype=float)
    step = 2. / 2**int(bits)
    if dither:
        rng = np.random.default_rng(seed)
        x = x + step * (rng.random(x.shape) - rng.random(x.shape))
    return np.clip(step * np.round(x / step), -1., 1.)


def quantization_snr(bits):
    """
    Signal-to-noise ratio of a full-scale sine quantized with `bits`
    bits, in dB: 6.02 bits + 1.76, from a noise power of step^2 / 12.
    """
    return 20 * np.log10(2.) * np.asarray(bits, dtype=float) \
        + 10 * np.log10(1.5)


def window_spectrum(window='hann', numSamples=64, offset=0.5, pad=16):
    """
    Spectrum of a windowed tone that is `offset` lines away from a line
    of the FFT.

    Parameters (default), (type):
    ------------------------------

        * window ('hann'), (str):
            a window of `scipy.signal.get_window`, e.g. 'boxcar',
            'hann', 'hamming', 'blackman' or 'flattop';

        * numSamples (64), (int):
            length of the block;

        * offset (0.5), (float):
            distance of the tone from the line numSamples / 4, in
            lines: 0 fits a whole number of periods in the block, and
            0.5 is the worst case;

        * pad (16), (int):
            zero padding factor of the fine spectrum;

    Return (type):
    --------------

        * lines (ndarray):
            line numbers of the FFT of the block;

        * level (ndarray):
            level at each line, in dB re the amplitude of the tone;

        * fineLines, fineLevel (ndarray):
            the same on a fine axis, which shows the shape between the
            lines.
    """
    n = np.arange(int(numSamples))
    weights = ss.get_window(window, int(numSamples), fftbins=True)
    tone = np.cos(2 * np.pi * (numSamples / 4 + offset) * n / numSamples)
    scale = 2 / np.sum(weights)
    with np.errstate(divide='ignore'):
        level = 20 * np.log10(np.abs(np.fft.rfft(tone * weights)) * scale)
        fine = 20 * np.log10(np.abs(np.fft.rfft(tone * weights,
                                                int(pad * numSamples)))
                             * scale)
    return (np.arange(level.size), level,
            np.arange(fine.size) / pad, fine)


def convolution_step(x, h, shift):
    """
    One sample of a convolution, with what makes it.

    Parameters (default), (type):
    ------------------------------

        * x, h (), (array-like):
            input signal and impulse response;

        * shift (), (int):
            index n of the output sample;

    Return (type):
    --------------

        * flipped (ndarray):
            h(n - k) over the indexes k of x: the impulse response
            flipped and moved to n;

        * product (ndarray):
            x(k) h(n - k);

        * value (float):
            the output sample y(n), the sum of the product.
    """
    x, h = np.asarray(x, dtype=float), np.asarray(h, dtype=float)
    k = np.arange(x.size)
    index = int(shift) - k
    inside = (index >= 0) & (index < h.size)
    flipped = np.where(inside, h[np.clip(index, 0, h.size - 1)], 0.)
    product = x * flipped
    return flipped, product, float(np.sum(product))


class SamplingDemo(Demo):
    """
    A tone, its samples, and the tone that those samples describe.

    Raise the frequency past half the sampling rate and the samples fall
    on a lower tone, the alias, which is what `play` lets you hear: the
    tone as sampled, held between samples.
    """

    title = 'Sampling and aliasing'
    sliders = (('frequency', 'Tone [Hz]', 50., 4000., 300., 10.),
               ('samplingRate', 'Sampling rate [Hz]', 500., 4000., 2000.,
                50.))

    def build(self, area):
        self.axes = self.figure.add_subplot(area)
        self.axes.set_xlabel('Time [ms]')
        self.axes.set_ylabel('Amplitude')
        time = np.linspace(0, 0.01, 2000)
        self._time = time
        self._tone, = self.axes.plot(time * 1000, 0 * time, color='0.6',
                                     label='tone')
        self._alias, = self.axes.plot(time * 1000, 0 * time,
                                      color='tab:red', linestyle='--',
                                      label='what the samples describe')
        self._samples, = self.axes.plot([], [], 'o', color='tab:blue',
                                        label='samples')
        self.axes.set_ylim(-1.3, 1.6)
        self.axes.legend(loc='upper right', fontsize=8, ncol=3)
        self._text = self.axes.text(0.01, 0.03, '',
                                    transform=self.axes.transAxes)

    @property
    def alias(self):
        """Frequency that the samples describe, in Hz."""
        return float(alias_frequency(self.values['frequency'],
                                     self.values['samplingRate']))

    def draw(self):
        f, fs = self.values['frequency'], self.values['samplingRate']
        # The sign of the alias follows the side of the nearest multiple.
        folded = f - fs * np.round(f / fs)
        instants = np.arange(0, 0.01, 1 / fs)
        self._tone.set_ydata(np.sin(2 * np.pi * f * self._time))
        self._alias.set_ydata(np.sin(2 * np.pi * folded * self._time))
        self._samples.set_data(instants * 1000,
                               np.sin(2 * np.pi * f * instants))
        self._text.set_text(
            'tone %g Hz, half the sampling rate %g Hz: the samples '
            'describe %g Hz%s' % (f, fs / 2, self.alias,
                                  '' if f <= fs / 2 else ' (alias)'))

    def sound(self):
        f, fs = self.values['frequency'], self.values['samplingRate']
        samples = 0.5 * np.sin(2 * np.pi * f * np.arange(0, 1.5, 1 / fs))
        return np.repeat(samples, int(round(44100 / fs))), 44100


class QuantizationDemo(Demo):
    """
    A sine rounded to a few bits, with its spectrum.

    With few bits and no dither the error follows the signal and shows
    as harmonics. Dither spreads it into a flat noise floor.
    """

    title = 'Quantization'
    sliders = (('bits', 'Bits', 2., 16., 4., 1.),
               ('level', 'Level [dB re full scale]', -60., 0., 0., 1.))
    choices = (('dither', 'Dither', ('off', 'on')),)
    samplingRate = 44100

    def build(self, area):
        grid = area.subgridspec(2, 1, hspace=0.35)
        self.waveAxes = self.figure.add_subplot(grid[0])
        self.spectrumAxes = self.figure.add_subplot(grid[1])
        self.waveAxes.set_xlabel('Time [ms]')
        self.spectrumAxes.set_xlabel('Frequency [Hz]')
        self.spectrumAxes.set_ylabel('Level [dB]')
        self._wave, = self.waveAxes.plot([], [], color='tab:blue',
                                         drawstyle='steps-mid')
        self._spectrum, = self.spectrumAxes.plot([], [], color='tab:blue',
                                                 linewidth=0.7)
        self.spectrumAxes.set_ylim(-140, 5)
        self.spectrumAxes.set_xlim(0, self.samplingRate / 2)
        self._text = self.spectrumAxes.text(
            0.99, 0.95, '', transform=self.spectrumAxes.transAxes,
            ha='right', va='top')

    def _signals(self):
        fs = self.samplingRate
        time = np.arange(fs) / fs
        clean = 10**(self.values['level'] / 20) * np.sin(2 * np.pi * 997.
                                                         * time)
        return clean, quantize(clean, self.values['bits'],
                               self.values['dither'] == 'on', seed=0)

    @property
    def snr(self):
        """Measured signal-to-noise ratio, in dB."""
        clean, quantized = self._signals()
        error = quantized - clean
        return float(10 * np.log10(np.mean(clean**2) / np.mean(error**2)))

    def draw(self):
        fs = self.samplingRate
        clean, quantized = self._signals()
        shown = slice(0, int(0.005 * fs))
        self._wave.set_data(1000 * np.arange(fs)[shown] / fs,
                            quantized[shown])
        self.waveAxes.relim()
        self.waveAxes.autoscale_view()
        window = np.hanning(fs)
        with np.errstate(divide='ignore'):
            level = 20 * np.log10(np.abs(np.fft.rfft(quantized * window))
                                  * 2 / np.sum(window))
        self._spectrum.set_data(np.fft.rfftfreq(fs, 1 / fs), level)
        self._text.set_text('measured SNR %.1f dB; 6.02 b + 1.76 for a '
                            'full-scale sine: %.1f dB'
                            % (self.snr,
                               quantization_snr(self.values['bits'])))

    def sound(self):
        return 0.5 * self._signals()[1] / 10**(self.values['level'] / 20), \
            self.samplingRate


class WindowDemo(Demo):
    """
    The spectrum of a tone that does not fall on a line of the FFT, for
    each window.
    """

    title = 'Windows and leakage'
    sliders = (('offset', 'Distance from a line [lines]', 0., 0.5, 0.5,
                0.05),)
    choices = (('window', 'Window', WINDOWS),)

    def build(self, area):
        self.axes = self.figure.add_subplot(area)
        self.axes.set_xlabel('FFT line')
        self.axes.set_ylabel('Level [dB re the tone]')
        self._fine, = self.axes.plot([], [], color='0.6')
        self._lines, = self.axes.plot([], [], 'o', color='tab:blue')
        self.axes.set_ylim(-120, 5)
        self.axes.set_xlim(0, 32)
        self._text = self.axes.text(0.99, 0.95, '',
                                    transform=self.axes.transAxes,
                                    ha='right', va='top')

    @property
    def peak(self):
        """Highest line of the spectrum, in dB re the tone: the error in
        the reading of the amplitude."""
        return float(np.max(window_spectrum(self.values['window'], 64,
                                            self.values['offset'])[1]))

    def draw(self):
        lines, level, fineLines, fine = window_spectrum(
            self.values['window'], 64, self.values['offset'])
        self._fine.set_data(fineLines, fine)
        self._lines.set_data(lines, level)
        self._text.set_text('highest line %.2f dB' % self.peak)


class ConvolutionDemo(Demo):
    """
    One output sample at a time: the input, the impulse response flipped
    and moved to that sample, their product and the output so far.
    """

    title = 'Convolution, step by step'
    sliders = (('shift', 'Output sample n', 0., 39., 5., 1.),)
    choices = (('response', 'Impulse response', ('decay', 'echo',
                                                 'average')),)

    def _signals(self):
        x = np.zeros(30)
        x[3:9] = 1.
        x[15:18] = [0.5, 1., 0.5]
        h = {'decay': 0.7**np.arange(10),
             'echo': np.r_[1., np.zeros(6), 0.6, np.zeros(2)],
             'average': np.full(5, 0.2)}[self.values['response']]
        return x, h

    def build(self, area):
        grid = area.subgridspec(3, 1, hspace=0.5)
        self.inputAxes = self.figure.add_subplot(grid[0])
        self.productAxes = self.figure.add_subplot(grid[1])
        self.outputAxes = self.figure.add_subplot(grid[2])
        for axes, label in ((self.inputAxes, 'x(k) and h(n - k)'),
                            (self.productAxes, 'x(k) h(n - k)'),
                            (self.outputAxes, 'y(n)')):
            axes.set_ylabel(label, fontsize=8)
            axes.set_xlim(-1, 40)

    @property
    def value(self):
        """The output sample at the shift of the slider."""
        x, h = self._signals()
        return convolution_step(x, h, self.values['shift'])[2]

    def draw(self):
        x, h = self._signals()
        n = int(self.values['shift'])
        flipped, product, value = convolution_step(x, h, n)
        k = np.arange(x.size)
        output = np.convolve(x, h)
        for axes in (self.inputAxes, self.productAxes, self.outputAxes):
            for artist in list(axes.lines) + list(axes.collections):
                artist.remove()
        self.inputAxes.vlines(k, 0, x, color='tab:blue')
        self.inputAxes.plot(k, x, 'o', color='tab:blue', markersize=3)
        self.inputAxes.vlines(k + 0.25, 0, flipped, color='tab:orange')
        self.inputAxes.plot(k + 0.25, flipped, 's', color='tab:orange',
                            markersize=3)
        self.productAxes.vlines(k, 0, product, color='tab:green')
        self.productAxes.plot(k, product, 'o', color='tab:green',
                              markersize=3)
        self.productAxes.set_ylim(-0.1, 1.2)
        done = np.arange(min(n + 1, output.size))
        self.outputAxes.vlines(done, 0, output[done], color='0.5')
        self.outputAxes.plot(done, output[done], 'o', color='0.3',
                             markersize=3)
        if n < output.size:
            self.outputAxes.plot([n], [output[n]], 'o', color='tab:red')
        self.outputAxes.set_ylim(-0.1, 1.1 * np.max(output))
        self.productAxes.set_title('y(%d) = sum of the product = %.3f'
                                   % (n, value), fontsize=9)
