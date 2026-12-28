# -*- coding: utf-8 -*-
"""
Sound synthesis and audio effects, opened up: what is inside the tools
that students of audio already use.

Synthesis:

    * additive: a sum of harmonics, each with its amplitude;
    * frequency modulation (Chowning, 1973): one sine whose frequency is
      swung by another. With the index I, the spectrum has the carrier
      and pairs of sidebands at fc +- n fm with the amplitudes J_n(I),
      so one number moves the timbre from a pure tone to a bright one;
    * the plucked string of Karplus and Strong (1983): a burst of noise
      going round a delay line with a mild low-pass filter, which decays
      and darkens as a string does.

Effects:

    * the reverberator of Schroeder (1962): four comb filters side by
      side, whose feedback gains set the reverberation time,
      g = 10^(-3 delay / T60), followed by two all-pass filters that
      make the echoes denser;
    * a peaking equalizer, a second-order filter that raises or lowers
      a band around f0;
    * a compressor: above the threshold, the level grows 1 / ratio dB
      for each dB at the input, with an attack and a release time.

They are the textbook forms, kept short so that they can be read. The
filter of the equalizer is the peaking biquad of the audio EQ cookbook
of Bristow-Johnson.

References:

    * J. M. Chowning, "The synthesis of complex audio spectra by means
      of frequency modulation", J. Audio Eng. Soc. 21 (7), 1973.
    * K. Karplus, A. Strong, "Digital synthesis of plucked-string and
      drum timbres", Computer Music J. 7 (2), 1983.
    * M. R. Schroeder, "Natural sounding artificial reverberation",
      J. Audio Eng. Soc. 10 (3), 1962.

Available functions and windows:

    >>> pytta.edu.synthesis.additive(frequency, amplitudes)
    >>> pytta.edu.synthesis.fm(carrier, modulator, index)
    >>> pytta.edu.synthesis.karplus_strong(frequency)
    >>> pytta.edu.synthesis.schroeder_reverb(signal, samplingRate, T60)
    >>> pytta.edu.synthesis.peaking_eq(signal, samplingRate, f0, gain, Q)
    >>> pytta.edu.synthesis.compressor(signal, samplingRate, threshold,
    ...                                ratio)
    >>> pytta.edu.synthesis.SynthDemo()
    >>> pytta.edu.synthesis.EffectsDemo()
"""

import numpy as np
import scipy.signal as ss

from ._demo import Demo
from .auralization import dry_signal


__all__ = ['additive', 'fm', 'karplus_strong', 'schroeder_reverb',
           'peaking_coefficients', 'peaking_eq', 'compressor', 'SynthDemo',
           'EffectsDemo']

_FS = 44100


def _time(duration, samplingRate):
    return np.arange(int(round(duration * samplingRate))) / samplingRate


def additive(frequency, amplitudes, duration=1., samplingRate=_FS):
    """
    Sum of harmonics of `frequency`, the n-th with the n-th value of
    `amplitudes`. A sawtooth has 1 / n, and a square wave 1 / n for odd
    n only.
    """
    time = _time(duration, samplingRate)
    return sum(a * np.sin(2 * np.pi * (n + 1) * frequency * time)
               for n, a in enumerate(amplitudes))


def fm(carrier, modulator, index, duration=1., samplingRate=_FS):
    """
    Frequency modulation: sin(2 pi fc t + I sin(2 pi fm t)).

    Its spectrum has the component fc + n fm with the amplitude J_n(I),
    the Bessel function of order n, for every whole n. With fm a whole
    multiple or fraction of fc the sound is harmonic, and otherwise it
    is like a bell.
    """
    time = _time(duration, samplingRate)
    return np.sin(2 * np.pi * carrier * time
                  + index * np.sin(2 * np.pi * modulator * time))


def karplus_strong(frequency, duration=1.5, decay=0.996, samplingRate=_FS,
                   seed=0):
    """
    Plucked string by the algorithm of Karplus and Strong.

    A delay line of N samples starts full of noise, and each sample
    that leaves it comes back as `decay` times the mean of itself and
    the next one. The pitch is samplingRate / (N + 1/2), the half
    sample being the delay of the mean.

    Parameters (default), (type):
    ------------------------------

        * frequency (), (float):
            pitch wanted, in Hz. The pitch obtained is the nearest that
            a whole number of samples allows;

        * duration (1.5), (float):
            duration, in seconds;

        * decay (0.996), (float):
            gain of each turn of the loop, below 1;

        * samplingRate (44100), (int):
            sampling rate, in Hz;

        * seed (0), (int):
            seed of the noise;

    Return (type):
    --------------

        * signal (ndarray):
            the sound of the string.
    """
    N = max(int(round(samplingRate / frequency - 0.5)), 2)
    numSamples = int(round(duration * samplingRate))
    out = np.zeros(numSamples + N + 1)
    burst = np.random.default_rng(seed).uniform(-1, 1, N + 1)
    # Without its mean: a constant goes round the loop with the least
    # loss of all, and would be left as an offset.
    out[:N + 1] = burst - np.mean(burst)
    for n in range(N + 1, out.size):
        out[n] = decay * 0.5 * (out[n - N] + out[n - N - 1])
    return out[:numSamples]


def schroeder_reverb(signal, samplingRate=_FS, T60=1.5, mix=0.3):
    """
    Reverberator of Schroeder: four comb filters in parallel and two
    all-pass filters in series.

    Each comb filter repeats the sound every `delay` seconds with the
    gain g = 10^(-3 delay / T60), so that its echoes fall 60 dB in T60.
    The delays, 29.7, 37.1, 41.1 and 43.7 ms, share no common factor.
    The all-pass filters, of 5 ms and 1.7 ms with a gain of 0.7, add no
    colour and multiply the number of echoes.

    Parameters (default), (type):
    ------------------------------

        * signal (), (array-like):
            dry sound, one channel;

        * samplingRate (44100), (int):
            sampling rate, in Hz;

        * T60 (1.5), (float):
            reverberation time, in seconds;

        * mix (0.3), (float):
            share of the reverberated sound in the output, from 0 to 1;

    Return (type):
    --------------

        * wet (ndarray):
            the sound with reverberation, longer than the input by T60.
    """
    x = np.r_[np.asarray(signal, dtype=float),
              np.zeros(int(T60 * samplingRate))]
    reverberated = np.zeros(x.size)
    for delay in (0.0297, 0.0371, 0.0411, 0.0437):
        D = int(round(delay * samplingRate))
        gain = 10**(-3 * D / samplingRate / T60)
        a = np.zeros(D + 1)
        a[0], a[D] = 1., -gain
        b = np.zeros(D + 1)
        b[D] = 1.
        reverberated += ss.lfilter(b, a, x) / 4
    for delay, gain in ((0.005, 0.7), (0.0017, 0.7)):
        D = int(round(delay * samplingRate))
        b = np.zeros(D + 1)
        a = np.zeros(D + 1)
        b[0], b[D] = -gain, 1.
        a[0], a[D] = 1., -gain
        reverberated = ss.lfilter(b, a, reverberated)
    return (1 - mix) * x + mix * reverberated


def peaking_coefficients(samplingRate, f0, gain, Q=1.):
    """
    Coefficients (b, a) of a peaking equalizer: `gain` dB at f0, 0 dB
    far from it, with a bandwidth of about f0 / Q.
    """
    A = 10**(gain / 40)
    w0 = 2 * np.pi * f0 / samplingRate
    alpha = np.sin(w0) / (2 * Q)
    b = np.array([1 + alpha * A, -2 * np.cos(w0), 1 - alpha * A])
    a = np.array([1 + alpha / A, -2 * np.cos(w0), 1 - alpha / A])
    return b / a[0], a / a[0]


def peaking_eq(signal, samplingRate, f0, gain, Q=1.):
    """Apply the peaking equalizer of `peaking_coefficients`."""
    b, a = peaking_coefficients(samplingRate, f0, gain, Q)
    return ss.lfilter(b, a, np.asarray(signal, dtype=float))


def compressor(signal, samplingRate=_FS, threshold=-20., ratio=4.,
               attack=0.005, release=0.1):
    """
    Dynamic range compressor.

    The level of the signal is followed with a fast rise (`attack`) and
    a slow fall (`release`). Above the threshold the gain is lowered so
    that the output level is threshold + (level - threshold) / ratio.
    The level is the one of the follower, which for a steady sine
    settles a little under its peak, and a sudden start passes at full
    level until the follower has risen.

    Parameters (default), (type):
    ------------------------------

        * signal (), (array-like):
            input, with a full scale of 1;

        * samplingRate (44100), (int):
            sampling rate, in Hz;

        * threshold (-20.), (float):
            level above which the gain falls, in dB re full scale;

        * ratio (4.), (float):
            dB at the input for each dB at the output above the
            threshold;

        * attack, release (0.005, 0.1), (float):
            time constants of the rise and of the fall of the level
            follower, in seconds;

    Return (type):
    --------------

        * compressed (ndarray):
            the output;

        * gain (ndarray):
            gain applied to each sample, in dB.
    """
    x = np.asarray(signal, dtype=float)
    rise = np.exp(-1 / (attack * samplingRate))
    fall = np.exp(-1 / (release * samplingRate))
    envelope = np.empty(x.size)
    level = 0.
    for n, value in enumerate(np.abs(x)):
        coefficient = rise if value > level else fall
        level = coefficient * level + (1 - coefficient) * value
        envelope[n] = level
    with np.errstate(divide='ignore'):
        levelDB = 20 * np.log10(envelope)
    over = np.maximum(levelDB - threshold, 0.)
    gain = -over * (1 - 1 / ratio)
    return x * 10**(gain / 20), gain


class SynthDemo(Demo):
    """
    Three ways to make a tone, with its spectrum: a sum of harmonics,
    frequency modulation and a plucked string.
    """

    title = 'Sound synthesis'
    sliders = (('frequency', 'Pitch [Hz]', 80., 880., 220., 1.),
               ('amount', 'Brightness (FM index, or harmonics)', 0., 10.,
                3., 0.1),
               ('ratio', 'FM modulator over carrier', 0.5, 4., 1., 0.01))
    choices = (('method', 'Method', ('FM', 'additive', 'plucked string')),)

    def build(self, area):
        self.axes = self.figure.add_subplot(area)
        self.axes.set_xlabel('Frequency [Hz]')
        self.axes.set_ylabel('Level [dB]')
        self._line, = self.axes.plot([], [], color='tab:blue',
                                     linewidth=0.8)
        self.axes.set_xlim(0, 6000)
        self.axes.set_ylim(-80, 5)

    def sound(self):
        v = self.values
        if v['method'] == 'FM':
            tone = fm(v['frequency'], v['ratio'] * v['frequency'],
                      v['amount'])
        elif v['method'] == 'additive':
            count = int(v['amount']) + 1
            tone = additive(v['frequency'], 1 / np.arange(1, count + 1))
        else:
            tone = karplus_strong(v['frequency'], 1.,
                                  0.99 + 0.0009 * v['amount'])
        return 0.5 * tone / np.max(np.abs(tone)), _FS

    def draw(self):
        tone, fs = self.sound()
        window = np.hanning(tone.size)
        with np.errstate(divide='ignore'):
            level = 20 * np.log10(np.abs(np.fft.rfft(tone * window))
                                  * 2 / np.sum(window))
        self._line.set_data(np.fft.rfftfreq(tone.size, 1 / fs),
                            level - np.max(level))
        self.axes.set_title(self.values['method'], fontsize=9)


class EffectsDemo(Demo):
    """
    A dry phrase through a reverberator, an equalizer or a compressor,
    with the waveform before and after.
    """

    title = 'Audio effects'
    samplingRate = 22050
    sliders = (('T60', 'Reverberation time [s]', 0.2, 4., 1.5, 0.1),
               ('f0', 'Equalizer frequency [Hz]', 100., 8000., 1000., 50.),
               ('gain', 'Equalizer gain [dB]', -18., 18., 9., 0.5),
               ('threshold', 'Compressor threshold [dB]', -40., 0., -20.,
                1.),
               ('ratio', 'Compressor ratio', 1., 20., 4., 0.5))
    choices = (('effect', 'Effect', ('reverberator', 'equalizer',
                                     'compressor', 'none')),)

    def build(self, area):
        self.axes = self.figure.add_subplot(area)
        self.axes.set_xlabel('Time [s]')
        self._dry = dry_signal(self.samplingRate)
        time = np.arange(self._dry.size) / self.samplingRate
        self.axes.plot(time, self._dry, color='0.7', label='dry')
        self._wet, = self.axes.plot([], [], color='tab:blue',
                                    linewidth=0.6, label='with the effect')
        self.axes.legend(fontsize=8, loc='upper right')
        self.axes.set_ylim(-1, 1)

    def sound(self):
        v, fs = self.values, self.samplingRate
        if v['effect'] == 'reverberator':
            out = schroeder_reverb(self._dry, fs, v['T60'])
        elif v['effect'] == 'equalizer':
            out = peaking_eq(self._dry, fs, v['f0'], v['gain'])
        elif v['effect'] == 'compressor':
            out = compressor(self._dry, fs, v['threshold'], v['ratio'])[0]
        else:
            out = self._dry
        return out, fs

    def draw(self):
        out, fs = self.sound()
        self._wet.set_data(np.arange(out.size) / fs, out)
        self.axes.set_xlim(0, out.size / fs)
        self.axes.set_title(self.values['effect'], fontsize=9)
