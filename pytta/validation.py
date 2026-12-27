# -*- coding: utf-8 -*-
"""
Validation of the room acoustic parameters against decays of known
parameters.

How far are the reverberation time, the clarity, the definition and the
centre time that `pytta.RoomAnalysis` gives from the true values? A
measured impulse response cannot tell, because its true values are not
known. This module uses impulse responses for which they are: white noise
with an exponential decay of reverberation time T, whose energy falls as
exp(-c t / T) with c = 6 ln(10). For that decay, in every band:

    EDT = T20 = T30 = T
    C80 = 10 lg(exp(0.08 c / T) - 1)   dB
    D50 = 1 - exp(-0.05 c / T)
    Ts  = T / c

One realization of the noise scatters around these values, so the analysis
is run on several and the mean is compared with the expected value. The
difference is given in units of the just noticeable difference of
ISO 3382-1:2009, Table A.1: 5 % for EDT, 1 dB for C80, 0.05 for D50 and
10 ms for Ts. The table has no value for T20 and T30, and the 5 % of EDT
is used for them, which is a choice of this module.

A result within one just noticeable difference means that the analysis
does not add an audible error for this kind of response. It does not
replace a comparison with measured responses analysed by several
laboratories, which needs data that are not distributed with PyTTa.

Available functions:

    >>> pytta.validation.JND
    >>> pytta.validation.expected_parameters(T)
    >>> pytta.validation.reference_decay(T)
    >>> pytta.validation.room_analysis(T, numRealizations)
    >>> pytta.validation.summary(result)
"""

import warnings

import numpy as np

from pytta.classes import SignalObj


__all__ = ['JND', 'expected_parameters', 'reference_decay',
           'room_analysis', 'summary']

_C = 6 * np.log(10)

#: Just noticeable differences: (value, True when relative to the
#: expected value).
JND = {'EDT': (0.05, True), 'T20': (0.05, True), 'T30': (0.05, True),
       'C80': (1.0, False), 'D50': (0.05, False), 'Ts': (0.010, False)}


def _signal_obj(signalType, time, samplingRate, comment):
    # The first argument is a string on purpose. SignalObj inspects the first
    # local variable of the calling frame, which may not be an array.
    return SignalObj(signalArray=time, domain='time',
                     samplingRate=samplingRate, signalType=signalType,
                     comment=comment)


def expected_parameters(T):
    """
    Parameters of an exponential decay with reverberation time `T`, in
    seconds: a dict with 'EDT', 'T20' and 'T30' in seconds, 'C80' in dB,
    'D50' as a fraction and 'Ts' in seconds.
    """
    T = float(T)
    return {'EDT': T, 'T20': T, 'T30': T,
            'C80': float(10 * np.log10(np.exp(0.08 * _C / T) - 1)),
            'D50': float(1 - np.exp(-0.05 * _C / T)),
            'Ts': T / _C}


def reference_decay(T=1., samplingRate=48000, duration=None, seed=None):
    """
    Impulse response of white Gaussian noise with an exponential decay.

    Parameters (default), (type):
    ------------------------------

        * T (1.), (float):
            reverberation time, in seconds;

        * samplingRate (48000), (int):
            sampling rate, in Hz;

        * duration (None), (float):
            length of the response, in seconds. None takes 2.5 T, in
            which the decay falls 150 dB;

        * seed (None), (int):
            seed of the random generator, for a repeatable response;

    Return (type):
    --------------

        * ir (SignalObj):
            the response, as an energy signal with one channel.
    """
    if duration is None:
        duration = 2.5 * T
    time = np.arange(int(round(duration * samplingRate))) / samplingRate
    noise = np.random.default_rng(seed).standard_normal(time.size)
    return _signal_obj('energy', noise * 10**(-3 * time / T), samplingRate,
                       'Reference decay, T = %g s' % T)


def room_analysis(T=1., numRealizations=10, nthOct=1, minFreq=125.,
                  maxFreq=4000., samplingRate=48000, seed=0, **kwargs):
    """
    Run `pytta.RoomAnalysis` on reference decays and compare its
    parameters with their expected values.

    Parameters (default), (type):
    ------------------------------

        * T (1.), (float):
            reverberation time of the reference decays, in seconds;

        * numRealizations (10), (int):
            number of decays, each with its own noise, over which the
            parameters are averaged;

        * nthOct (1), (int):
            1 for octave bands, 3 for one-third octave bands;

        * minFreq, maxFreq (125., 4000.), (float):
            lowest and highest band, in Hz;

        * samplingRate (48000), (int):
            sampling rate, in Hz;

        * seed (0), (int):
            seed of the first decay. The others take the next ones;

        * kwargs:
            passed to `RoomAnalysis`, e.g. `bypassLundeby`;

    Return (type):
    --------------

        * result (dict):
            'bands', the centre frequencies in Hz; 'T' and
            'numRealizations'; and, for each of 'EDT', 'T20', 'T30',
            'C80', 'D50' and 'Ts', a dict with:

            - 'expected': the value of the exponential decay;
            - 'mean', 'std': mean and standard deviation over the
              decays, by band. D50 is a fraction and Ts is in seconds;
            - 'deviation': mean minus expected;
            - 'jnd': the deviation in just noticeable differences;
            - 'within': True where it is within one of them.
    """
    from pytta.classes import RoomAnalysis
    expected = expected_parameters(T)
    collected = {name: [] for name in JND}
    bands = None
    for k in range(int(numRealizations)):
        ir = reference_decay(T, samplingRate, seed=seed + k)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            analysis = RoomAnalysis(ir, nthOct=nthOct, minFreq=minFreq,
                                    maxFreq=maxFreq, **kwargs)
        bands = np.asarray(analysis.bands, dtype=float)
        for name in JND:
            values = np.asarray(getattr(analysis, name), dtype=float)
            # RoomAnalysis gives the definition in percent.
            collected[name].append(values / 100 if name == 'D50' else values)
    result = {'bands': bands, 'T': float(T),
              'numRealizations': int(numRealizations)}
    for name, (size, relative) in JND.items():
        values = np.array(collected[name])
        mean = np.mean(values, axis=0)
        deviation = mean - expected[name]
        unit = size * expected[name] if relative else size
        result[name] = {'expected': expected[name], 'mean': mean,
                        'std': np.std(values, axis=0),
                        'deviation': deviation, 'jnd': deviation / unit,
                        'within': np.abs(deviation) <= unit}
    return result


def summary(result):
    """
    Text table of a result of `room_analysis`: for each parameter, the
    expected value and, by band, the mean, the deviation in just
    noticeable differences and a mark where it is beyond one of them.
    """
    bands = result['bands']
    lines = ['Reference decays with T = %g s, mean of %d'
             % (result['T'], result['numRealizations']),
             'Band [Hz]   ' + ''.join('%11g' % band for band in bands)]
    scale = {'D50': 1., 'Ts': 1000.}
    unit = {'EDT': 's', 'T20': 's', 'T30': 's', 'C80': 'dB', 'D50': '',
            'Ts': 'ms'}
    for name in JND:
        entry, factor = result[name], scale.get(name, 1.)
        lines.append('%-4s expected %.3f %s' % (name,
                                                entry['expected'] * factor,
                                                unit[name]))
        lines.append('  mean      ' + ''.join('%11.3f' % (value * factor)
                                              for value in entry['mean']))
        lines.append('  in JND    ' + ''.join(
            '%10.2f%s' % (value, ' ' if ok else '*')
            for value, ok in zip(entry['jnd'], entry['within'])))
    lines.append('* beyond one just noticeable difference')
    return '\n'.join(lines)
