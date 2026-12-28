# -*- coding: utf-8 -*-
"""
Intermodulation distortion with two tones, IEC 60268-3.

A system that is not linear, driven by two tones of frequencies f1 and f2,
gives out components at sums and differences of them. Two measures of
IEC 60268-3:2018 are computed here from the response to the two tones:

    * the modulation distortion (15.12.7), with a low tone f1 and a high
      tone f2 in an amplitude ratio of 4:1. The second order is the
      arithmetic sum of the components at f2 + f1 and f2 - f1 over the
      component at f2, and the third order the same with f2 + 2 f1 and
      f2 - 2 f1. It is what is usually called SMPTE or DIN
      intermodulation, by the pairs of tones of those documents;
    * the difference-frequency distortion (15.12.8), with two tones of
      equal amplitude close to each other, 80 Hz apart in the standard.
      The second order is the component at f2 - f1 over twice the one at
      f2, and the third order the sum of those at 2 f2 - f1 and 2 f1 - f2
      over the same reference. It is what is usually called CCIF
      intermodulation.

The clauses were read in BS EN IEC 60268-3:2018. The pairs of tones in
`PAIRS` are the customary ones of each name, and the documents that
define them (SMPTE RP 120, DIN 45403, the CCIF recommendation) were not
read: their own definitions of the result can differ from the one of the
IEC, for instance by an rms sum of the sidebands in place of the
arithmetic sum. The dynamic intermodulation distortion (15.12.9) is not
covered.

Available functions:

    >>> pytta.intermodulation.PAIRS
    >>> pytta.intermodulation.two_tone(f1, f2, ratio)
    >>> pytta.intermodulation.component(signal, frequency)
    >>> pytta.intermodulation.modulation_distortion(signal, f1, f2)
    >>> pytta.intermodulation.difference_frequency_distortion(signal, f1, f2)
"""

import numpy as np
import scipy.signal as ss

from pytta.classes import SignalObj


__all__ = ['PAIRS', 'two_tone', 'component', 'modulation_distortion',
           'difference_frequency_distortion']

#: Customary pairs of tones: (f1 in Hz, f2 in Hz, amplitude ratio f1:f2).
PAIRS = {'smpte': (60., 7000., 4.), 'din': (250., 8000., 4.),
         'ccif': (19000., 20000., 1.)}


def _signal_obj(signalType, time, samplingRate, comment):
    # The first argument is a string on purpose. SignalObj inspects the first
    # local variable of the calling frame, which may not be an array.
    return SignalObj(signalArray=time, domain='time',
                     samplingRate=samplingRate, signalType=signalType,
                     comment=comment)


def two_tone(f1=60., f2=7000., ratio=4., duration=2., samplingRate=44100,
             peak=1.):
    """
    Sum of two sine tones, the excitation of the intermodulation tests.

    Parameters (default), (type):
    ------------------------------

        * f1, f2 (60., 7000.), (float | str):
            frequencies of the two tones, in Hz. A key of `PAIRS` given
            as `f1` ('smpte', 'din' or 'ccif') sets f1, f2 and the ratio;

        * ratio (4.), (float):
            amplitude of the tone f1 over that of the tone f2: 4 for the
            modulation distortion and 1 for the difference-frequency
            distortion;

        * duration (2.), (float):
            duration, in seconds;

        * samplingRate (44100), (int):
            sampling rate, in Hz;

        * peak (1.), (float):
            sum of the amplitudes of the two tones, which the peak of
            the signal reaches;

    Return (type):
    --------------

        * signal (SignalObj):
            the two tones, with one channel.
    """
    if isinstance(f1, str):
        if f1 not in PAIRS:
            raise ValueError("The pairs of tones are %s." % sorted(PAIRS))
        f1, f2, ratio = PAIRS[f1]
    if not 0 < f1 < f2 < samplingRate / 2:
        raise ValueError("The frequencies must obey 0 < f1 < f2 < half the "
                         "sampling rate.")
    time = np.arange(int(round(duration * samplingRate))) / samplingRate
    a2 = peak / (1 + ratio)
    tones = ratio * a2 * np.sin(2 * np.pi * f1 * time) \
        + a2 * np.sin(2 * np.pi * f2 * time)
    return _signal_obj('power', tones, samplingRate,
                       'Two tones, %g Hz and %g Hz, %g:1' % (f1, f2, ratio))


def _channel(signal, samplingRate):
    if hasattr(signal, 'timeSignal'):
        samplingRate = signal.samplingRate
        signal = signal.timeSignal
    if samplingRate is None:
        raise ValueError("An array needs its 'samplingRate'.")
    x = np.squeeze(np.asarray(signal, dtype=float))
    if x.ndim != 1:
        raise ValueError("The signal must have one channel.")
    return x, samplingRate


def component(signal, frequency, samplingRate=None):
    """
    Amplitude of the sinusoidal component of a signal at a frequency.

    The signal is weighted by a four-term Blackman-Harris window and
    projected on a complex exponential of the given frequency, which need
    not fall on a line of the FFT. The side lobes of the window are 92 dB
    down, and its main lobe is 4 / T wide to each side, with T the
    duration: components closer than that to a strong tone cannot be told
    from it.

    Parameters (default), (type):
    ------------------------------

        * signal (), (SignalObj | ndarray):
            one channel;

        * frequency (), (float):
            frequency of the component, in Hz;

        * samplingRate (None), (int):
            sampling rate of an array. Not used with a SignalObj;

    Return (type):
    --------------

        * amplitude (float):
            peak amplitude of the component, in the unit of the signal.
    """
    x, samplingRate = _channel(signal, samplingRate)
    window = ss.windows.blackmanharris(x.size, sym=False)
    time = np.arange(x.size) / samplingRate
    projection = np.sum(window * x * np.exp(-2j * np.pi * frequency * time))
    return float(2 * np.abs(projection) / np.sum(window))


def _check(x, samplingRate, f1, f2, frequencies):
    if not 0 < f1 < f2:
        raise ValueError("The frequencies must obey 0 < f1 < f2.")
    resolution = 4 * samplingRate / x.size
    listed = np.sort(np.abs(np.r_[frequencies, f1, f2]))
    if listed[0] < resolution or np.min(np.diff(listed)) < resolution:
        raise ValueError("The signal is too short to separate these "
                         "components: they are less than %.1f Hz apart, or "
                         "from 0 Hz." % resolution)
    if listed[-1] >= samplingRate / 2:
        raise ValueError("A component is above half the sampling rate.")


def modulation_distortion(signal, f1, f2, samplingRate=None):
    """
    Modulation distortion of the second and third orders (IEC 60268-3,
    15.12.7).

    d_m,2 = (U(f2 + f1) + U(f2 - f1)) / U(f2) and
    d_m,3 = (U(f2 + 2 f1) + U(f2 - 2 f1)) / U(f2), in percent of the
    component at f2. The standard also refers them to the reference
    output, U(f1) + U(f2), which for an amplitude ratio of 4:1 is five
    times U(f2).

    Parameters (default), (type):
    ------------------------------

        * signal (), (SignalObj | ndarray):
            response of the system to the two tones, one channel;

        * f1, f2 (), (float):
            frequencies of the low and of the high tone, in Hz;

        * samplingRate (None), (int):
            sampling rate of an array. Not used with a SignalObj;

    Return (type):
    --------------

        * result (dict):

            - 'd2', 'd3': second and third order, in percent of U(f2);
            - 'd2_ref', 'd3_ref': the same in percent of the reference
              output U(f1) + U(f2);
            - 'U1', 'U2': amplitudes of the two tones at the output.
    """
    x, samplingRate = _channel(signal, samplingRate)
    sidebands = [f2 + f1, f2 - f1, f2 + 2 * f1, f2 - 2 * f1]
    _check(x, samplingRate, f1, f2, sidebands)
    U1, U2 = (component(x, f, samplingRate) for f in (f1, f2))
    upper2, lower2, upper3, lower3 = (component(x, f, samplingRate)
                                      for f in sidebands)
    second, third = upper2 + lower2, upper3 + lower3
    return {'d2': 100 * second / U2, 'd3': 100 * third / U2,
            'd2_ref': 100 * second / (U1 + U2),
            'd3_ref': 100 * third / (U1 + U2), 'U1': U1, 'U2': U2}


def difference_frequency_distortion(signal, f1, f2, samplingRate=None):
    """
    Difference-frequency distortion of the second and third orders
    (IEC 60268-3, 15.12.8).

    d_d,2 = U(f2 - f1) / U_ref and
    d_d,3 = (U(2 f2 - f1) + U(2 f1 - f2)) / U_ref, in percent, with the
    reference U_ref = 2 U(f2).

    Parameters (default), (type):
    ------------------------------

        * signal (), (SignalObj | ndarray):
            response of the system to two tones of equal amplitude, one
            channel;

        * f1, f2 (), (float):
            frequencies of the two tones, in Hz. The standard takes them
            80 Hz apart unless there is a reason for another difference;

        * samplingRate (None), (int):
            sampling rate of an array. Not used with a SignalObj;

    Return (type):
    --------------

        * result (dict):

            - 'd2', 'd3': second and third order, in percent of U_ref;
            - 'U1', 'U2': amplitudes of the two tones at the output.
    """
    x, samplingRate = _channel(signal, samplingRate)
    products = [f2 - f1, 2 * f2 - f1, 2 * f1 - f2]
    _check(x, samplingRate, f1, f2, products)
    U1, U2 = (component(x, f, samplingRate) for f in (f1, f2))
    second, upper3, lower3 = (component(x, f, samplingRate)
                              for f in products)
    return {'d2': 100 * second / (2 * U2),
            'd3': 100 * (upper3 + lower3) / (2 * U2), 'U1': U1, 'U2': U2}
