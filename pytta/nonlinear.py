# -*- coding: utf-8 -*-
"""
Measurement of weakly nonlinear systems with the synchronized swept sine.

An exponential sweep separates the harmonic distortion products of a system
from its linear response, each one as an impulse response that arrives
before the linear one (Farina, 2000). With an arbitrary sweep the phase of
those higher harmonic responses depends on the sweep. Novak et al. (2015)
synchronize it: the sweep

    x(t) = sin(2 pi f1 L exp(t / L)),    L = round(f1 T / ln(f2 / f1)) / f1

has a whole number of periods of f1 in the time L, so that its phase a time
L ln(n) later is exactly n times its phase now. The n-th harmonic of the
response then is a copy of what a sweep would produce L ln(n) earlier, and
its impulse response sits exactly L ln(n) before the linear one. Shifting
it back by that time gives the higher harmonic frequency response H_n with
the right phase.

Convention: for the input sin(phi), the n-th harmonic at the output is
|H_n| sin(n phi + arg(H_n)), and H_n is given at the frequency of the
harmonic, n times the one of the input.

The deconvolution divides by the spectrum of the sweep in closed form
(Novak et al., 2015), obtained by the stationary phase approximation,

    X(f) = 1/2 sqrt(L / f) exp(j (2 pi f L (1 - ln(f / f1)) - pi / 4)),

which against the FFT of the sweep is right within 0.1 % at 1 kHz for a
sweep of 5 s from 20 Hz to 20 kHz. The sweep that is played starts and
stops, which the closed form does not describe, so the result is wrong
close to the two ends of the band: without fades, a linear system came out
1.4 % off at 0.86 freqMax, and with fades of 20 ms it was right up to the
frequencies that the fade covers. For that reason the sweep has fades by
default, and the responses are not given at the frequencies that they
cover. The sweep should go beyond the band of interest on both sides.

References:

    * A. Novak, P. Lotton, L. Simon, "Synchronized swept-sine: theory,
      application, and implementation", J. Audio Eng. Soc. 63 (10),
      786-798, 2015.
    * A. Farina, "Simultaneous measurement of impulse response and
      distortion with a swept-sine technique", 108th AES Convention, 2000.

Available functions:

    >>> pytta.nonlinear.sweep_rate(freqMin, freqMax, duration)
    >>> pytta.nonlinear.synchronized_sweep(freqMin, freqMax, duration)
    >>> pytta.nonlinear.harmonic_responses(recording, freqMin, freqMax,
    ...                                    duration)
"""

import numpy as np

from pytta.classes import SignalObj


__all__ = ['sweep_rate', 'synchronized_sweep', 'harmonic_responses']


def sweep_rate(freqMin, freqMax, duration):
    """
    Rate L and exact duration of the synchronized sweep.

    Parameters (default), (type):
    ------------------------------

        * freqMin (), (float):
            first frequency of the sweep, f1, in Hz;

        * freqMax (), (float):
            last frequency of the sweep, f2, in Hz;

        * duration (), (float):
            wanted duration, in seconds;

    Return (type):
    --------------

        * L (float):
            rate of the sweep, in seconds: the frequency grows by the
            factor e in the time L, and f1 L is a whole number;

        * duration (float):
            L ln(f2 / f1), the duration that the rounding of L leaves,
            in seconds.
    """
    if not 0 < freqMin < freqMax:
        raise ValueError("The frequencies must obey 0 < freqMin < freqMax.")
    octaves = np.log(freqMax / freqMin)
    L = np.round(freqMin * duration / octaves) / freqMin
    if L <= 0:
        raise ValueError("'duration' is too short: it must hold at least "
                         "half a period of freqMin for each factor e of "
                         "the frequency range.")
    return L, L * octaves


def _signal_obj(signalType, time, samplingRate, freqMin, freqMax, comment):
    # The first argument is a string on purpose. SignalObj inspects the first
    # local variable of the calling frame, which may not be an array.
    return SignalObj(signalArray=time, domain='time',
                     samplingRate=samplingRate, signalType=signalType,
                     freqMin=freqMin, freqMax=freqMax, comment=comment)


def synchronized_sweep(freqMin=20., freqMax=20000., duration=5.,
                       samplingRate=44100, fade=0.02):
    """
    Synchronized exponential sweep of Novak et al. (2015).

    The duration is adjusted so that the rate of the sweep is a whole
    number of periods of freqMin (see `sweep_rate`), and the sweep is not
    padded with silence. The harmonic n needs freqMax n below half the
    sampling rate to be measured up to the end of the sweep.

    Parameters (default), (type):
    ------------------------------

        * freqMin (20.), (float):
            first frequency, in Hz;

        * freqMax (20000.), (float):
            last frequency, in Hz;

        * duration (5.), (float):
            wanted duration, in seconds;

        * samplingRate (44100), (int):
            sampling rate, in Hz;

        * fade (0.02), (float):
            length, in seconds, of the raised cosine fades at the start
            and at the end. In that time the frequency changes by the
            factor exp(fade / L), and `harmonic_responses` leaves that
            part of the band out;

    Return (type):
    --------------

        * sweep (SignalObj):
            the sweep, with one channel.
    """
    L, duration = sweep_rate(freqMin, freqMax, duration)
    if freqMax > samplingRate / 2:
        raise ValueError("'freqMax' is above half the sampling rate.")
    time = np.arange(int(np.floor(duration * samplingRate))) / samplingRate
    sweep = np.sin(2 * np.pi * freqMin * L * np.exp(time / L))
    numFade = int(round(fade * samplingRate))
    if numFade > 0:
        ramp = 0.5 - 0.5 * np.cos(np.pi * np.arange(numFade) / numFade)
        sweep[:numFade] *= ramp
        sweep[-numFade:] *= ramp[::-1]
    return _signal_obj('power', sweep, samplingRate, freqMin, freqMax,
                       'Synchronized swept sine, L = %g s' % L)


def harmonic_responses(recording, freqMin, freqMax, duration,
                       numHarmonics=3, irLength=None, samplingRate=None,
                       fade=0.02):
    """
    Higher harmonic frequency responses from the response to a
    synchronized sweep.

    The recording has to start together with the sweep. A delay of the
    measurement chain stays in the responses, as it would in a transfer
    function, and each one is cut from 10 % of `irLength` before its
    expected position.

    Parameters (default), (type):
    ------------------------------

        * recording (), (SignalObj | ndarray):
            response of the system to `synchronized_sweep`, as long as
            the sweep or longer. An array holds one channel, or one per
            column;

        * freqMin, freqMax, duration:
            the values given to `synchronized_sweep`;

        * numHarmonics (3), (int):
            number of responses, the linear one included;

        * irLength (None), (float):
            length of each impulse response, in seconds. The responses
            of the harmonics n and n + 1 are L ln((n + 1) / n) apart, so
            the default is the distance between the last two wanted, and
            a longer one raises an error. A longer sweep gives more
            room;

        * samplingRate (None), (int):
            sampling rate of an array. Not used with a SignalObj;

        * fade (0.02), (float):
            the fade given to `synchronized_sweep`, in seconds;

    Return (type):
    --------------

        * freqVector (ndarray):
            frequencies, in Hz;

        * H (ndarray):
            complex array (frequencies, numHarmonics, channels). H[:, 0]
            is the linear response and H[:, n - 1] the response of the
            harmonic n at the frequency of the harmonic. It is nan
            outside the band that the sweep excites at full level for
            that harmonic, from n freqMin exp(fade / L) to
            n freqMax exp(-fade / L).
    """
    if hasattr(recording, 'timeSignal'):
        samplingRate = recording.samplingRate
        recording = recording.timeSignal
    if samplingRate is None:
        raise ValueError("An array needs its 'samplingRate'.")
    y = np.array(recording, dtype=float, ndmin=2)
    if y.shape[0] == 1:
        y = y.T
    numHarmonics = int(numHarmonics)
    if numHarmonics < 1:
        raise ValueError("'numHarmonics' must be at least 1.")
    L, duration = sweep_rate(freqMin, freqMax, duration)
    if y.shape[0] < int(np.floor(duration * samplingRate)):
        raise ValueError("The recording is shorter than the sweep.")
    gap = L * np.log((numHarmonics + 1) / numHarmonics)
    if irLength is None:
        irLength = gap
    elif irLength > gap:
        raise ValueError("'irLength' is %g s, and the responses of the last "
                         "two harmonics are %g s apart. Use a longer sweep "
                         "or fewer harmonics." % (irLength, gap))
    # Room for the earliest response, L ln(numHarmonics) before the linear.
    numSamples = y.shape[0] + int(np.ceil(
        (L * np.log(numHarmonics) + irLength) * samplingRate))
    numFFT = int(2**np.ceil(np.log2(numSamples)))
    freq = np.fft.rfftfreq(numFFT, 1 / samplingRate)
    sweep = np.zeros(freq.size, dtype=complex)
    sweep[1:] = 0.5 * np.sqrt(L / freq[1:]) * np.exp(1j * (
        2 * np.pi * freq[1:] * L * (1 - np.log(freq[1:] / freqMin))
        - np.pi / 4))
    spectrum = np.fft.rfft(y, numFFT, axis=0) / samplingRate
    response = np.zeros_like(spectrum)
    response[1:] = spectrum[1:] / sweep[1:, None]

    # Each response from 10 % of irLength before its position, with
    # raised cosine edges of 5 % of irLength on each side.
    numBefore = int(round(0.1 * irLength * samplingRate))
    numAfter = int(round(0.9 * irLength * samplingRate))
    numEdge = max(numBefore // 2, 1)
    window = np.ones(numBefore + numAfter)
    edge = 0.5 - 0.5 * np.cos(np.pi * (np.arange(numEdge) + 0.5) / numEdge)
    window[:numEdge] = edge
    window[-numEdge:] = edge[::-1]
    index = np.arange(-numBefore, numAfter) % numFFT

    H = np.full((freq.size, numHarmonics, y.shape[1]), np.nan + 0j)
    for n in range(1, numHarmonics + 1):
        shift = np.exp(-2j * np.pi * freq * L * np.log(n))
        ir = np.fft.irfft(response * shift[:, None], numFFT, axis=0)
        cut = np.zeros_like(ir)
        cut[index] = ir[index] * window[:, None]
        inBand = (freq >= n * freqMin * np.exp(fade / L)) \
            & (freq <= n * freqMax * np.exp(-fade / L))
        H[inBand, n - 1] = np.fft.rfft(cut, axis=0)[inBand]
    return freq, H
