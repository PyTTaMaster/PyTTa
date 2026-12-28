# -*- coding: utf-8 -*-
"""
Frequency response correction of a measurement microphone.

The sensitivity that PyTTa keeps for each channel is one number, valid at
the frequency of the calibrator. A microphone also has a frequency
response, which the maker of a measurement microphone delivers as a
calibration file: a text file with the frequency, the response in dB
relative to the nominal sensitivity and, in some, the phase in degrees.
The correction is the opposite of that response.

    * `read_curve` and `write_curve` deal with the text file, in the
      layout used by miniDSP for the UMIK microphones and by Room EQ
      Wizard: comment lines, and lines of two or three numbers;
    * `interpolate` gives the response at any frequency;
    * `apply_curve` corrects a recording;
    * `comparison_curve` gives the response of a microphone from a
      recording made together with a reference microphone in the same
      sound field, the comparison method.

The layout of the file was written from files of that kind and not from
a specification, so the reading is lenient: any line that does not start
with a number is taken as a comment.

Available functions:

    >>> pytta.microphone.read_curve(fileName)
    >>> pytta.microphone.write_curve(fileName, frequency, level)
    >>> pytta.microphone.interpolate(curve, frequency)
    >>> pytta.microphone.apply_curve(signal, curve)
    >>> pytta.microphone.comparison_curve(reference, test, samplingRate)
"""

import re

import numpy as np
import scipy.signal as ss

from pytta.classes import SignalObj


__all__ = ['read_curve', 'write_curve', 'interpolate', 'apply_curve',
           'comparison_curve']


def _signal_obj(signalType, time, samplingRate, comment):
    # The first argument is a string on purpose. SignalObj inspects the first
    # local variable of the calling frame, which may not be an array.
    return SignalObj(signalArray=time, domain='time',
                     samplingRate=samplingRate, signalType=signalType,
                     comment=comment)


def read_curve(fileName):
    """
    Read the calibration file of a microphone.

    Parameters (default), (type):
    ------------------------------

        * fileName (), (str):
            text file with one frequency on each line: frequency in Hz,
            response in dB and, optionally, phase in degrees, separated
            by spaces, tabs, commas or semicolons. Lines that do not
            start with a number are comments;

    Return (type):
    --------------

        * curve (dict):

            - 'frequency': frequencies, in Hz, in rising order;
            - 'level': response of the microphone, in dB relative to
              its nominal sensitivity;
            - 'phase': phase in degrees, or None when the file has
              none;
            - 'sensitivity': the value of a 'Sens Factor' written in
              the comments, in dB, as in the files of miniDSP, or None.
    """
    rows, sensitivity = [], None
    with open(fileName, 'r', errors='replace') as file:
        for line in file:
            found = re.search(r'Sens\s*Factor\s*=\s*([-+]?[\d.]+)\s*dB',
                              line, re.IGNORECASE)
            if found:
                sensitivity = float(found.group(1))
            fields = re.split(r'[\s,;]+', line.strip())
            try:
                numbers = [float(field) for field in fields[:3] if field]
            except ValueError:
                continue
            if len(numbers) >= 2:
                rows.append(numbers)
    if not rows:
        raise ValueError("No line of the file has a frequency and a level.")
    rows.sort(key=lambda row: row[0])
    hasPhase = all(len(row) == 3 for row in rows)
    return {'frequency': np.array([row[0] for row in rows]),
            'level': np.array([row[1] for row in rows]),
            'phase': np.array([row[2] for row in rows]) if hasPhase
            else None,
            'sensitivity': sensitivity}


def write_curve(fileName, frequency, level, phase=None, comment=''):
    """
    Write a calibration file that `read_curve` reads: a comment line
    and one line for each frequency, with the frequency in Hz, the
    response in dB and, when given, the phase in degrees.
    """
    columns = [np.asarray(frequency, dtype=float),
               np.asarray(level, dtype=float)]
    if phase is not None:
        columns.append(np.asarray(phase, dtype=float))
    with open(fileName, 'w') as file:
        file.write('* %s\n' % (comment or 'Microphone calibration curve'))
        for row in zip(*columns):
            file.write('\t'.join('%.4f' % value for value in row) + '\n')


def _at(curve, frequency, key):
    # Linear in the logarithm of the frequency, and held outside.
    known = np.log(np.asarray(curve['frequency'], dtype=float))
    wanted = np.log(np.maximum(np.asarray(frequency, dtype=float),
                               1e-6))
    return np.interp(wanted, known, np.asarray(curve[key], dtype=float))


def interpolate(curve, frequency):
    """
    Response of the microphone at any frequency, in dB: linear between
    the points of the curve on a logarithmic frequency axis, and held at
    the first and last values outside its range.
    """
    return _at(curve, frequency, 'level')


def apply_curve(signal, curve, samplingRate=None, maxGain=20.):
    """
    Correct a recording for the frequency response of its microphone.

    The spectrum is divided by the response of the curve. With a curve
    that has no phase only the magnitude is corrected, which leaves the
    phase of the recording as it is.

    Parameters (default), (type):
    ------------------------------

        * signal (), (SignalObj | ndarray):
            recording. An array holds one channel, or one per column;

        * curve (), (dict):
            curve from `read_curve` or `comparison_curve`;

        * samplingRate (None), (int):
            sampling rate of an array. Not used with SignalObj;

        * maxGain (20.), (float):
            largest gain of the correction, in dB. Where the microphone
            is weaker than that, the correction stops there, since
            more gain would mostly raise noise;

    Return (type):
    --------------

        * corrected (SignalObj | ndarray):
            corrected recording, of the same type and shape.
    """
    isObject = hasattr(signal, 'timeSignal')
    if isObject:
        samplingRate = signal.samplingRate
        time = np.asarray(signal.timeSignal, dtype=float)
    else:
        time = np.asarray(signal, dtype=float)
    if samplingRate is None:
        raise ValueError("An array needs its 'samplingRate'.")
    frequency = np.fft.rfftfreq(time.shape[0], 1 / samplingRate)
    gain = np.minimum(-interpolate(curve, frequency), maxGain)
    correction = 10**(gain / 20) + 0j
    if curve.get('phase') is not None:
        correction *= np.exp(-1j * np.deg2rad(_at(curve, frequency,
                                                  'phase')))
        correction[0] = np.abs(correction[0])
    spectrum = np.fft.rfft(time, axis=0)
    shape = (-1,) + (1,) * (time.ndim - 1)
    corrected = np.fft.irfft(spectrum * correction.reshape(shape),
                             n=time.shape[0], axis=0)
    if isObject:
        return _signal_obj(signal.signalType, corrected, samplingRate,
                           'Microphone response corrected')
    return corrected


def comparison_curve(reference, test, samplingRate=None, fraction=3,
                     minFreq=20., maxFreq=20000., numSamples=8192):
    """
    Response of a microphone by comparison with a reference microphone,
    from two recordings of the same sound field.

    The two microphones are put side by side, or one after the other at
    the same point (substitution), in a field of broadband noise. The
    curve is the difference of the two levels in fractional octave
    bands, so it holds the response of the microphone under test
    relative to the reference one, sensitivities included. Above the
    frequency where the distance between the two capsules is a fraction
    of the wavelength, only substitution gives a valid curve.

    Parameters (default), (type):
    ------------------------------

        * reference (), (SignalObj | ndarray):
            recording of the reference microphone, one channel, already
            corrected by its own curve if it has one;

        * test (), (SignalObj | ndarray):
            recording of the microphone under test, one channel;

        * samplingRate (None), (int):
            sampling rate of arrays. Not used with SignalObj;

        * fraction (3), (int):
            bands per octave;

        * minFreq (20.), (float), maxFreq (20000.), (float):
            range of the centre frequencies, in Hz, cut at 0.4 times
            the sampling rate;

        * numSamples (8192), (int):
            length of the blocks of the spectra;

    Return (type):
    --------------

        * curve (dict):
            'frequency', the exact centre frequencies of the bands,
            'level', the level of the microphone under test over the
            reference one, in dB, 'phase', None, and 'sensitivity',
            None. It can be given to `apply_curve` and to
            `write_curve`.
    """
    channels = []
    for signal in (reference, test):
        if hasattr(signal, 'timeSignal'):
            samplingRate = signal.samplingRate
            signal = signal.timeSignal
        x = np.squeeze(np.asarray(signal, dtype=float))
        if x.ndim != 1:
            raise ValueError("Each recording must have one channel.")
        channels.append(x)
    if samplingRate is None:
        raise ValueError("Arrays need their 'samplingRate'.")
    spectra = []
    for x in channels:
        frequency, power = ss.welch(x, samplingRate, nperseg=numSamples)
        spectra.append(power)
    maxFreq = min(maxFreq, 0.4 * samplingRate)
    first = int(np.ceil(fraction * np.log2(minFreq / 1000.)))
    last = int(np.floor(fraction * np.log2(maxFreq / 1000.)))
    centres, levels = [], []
    for index in range(first, last + 1):
        centre = 1000. * 2**(index / fraction)
        inside = (frequency >= centre * 2**(-0.5 / fraction)) \
            & (frequency < centre * 2**(0.5 / fraction))
        if np.count_nonzero(inside) < 2:
            continue
        centres.append(centre)
        levels.append(10 * np.log10(np.sum(spectra[1][inside])
                                    / np.sum(spectra[0][inside])))
    return {'frequency': np.array(centres), 'level': np.array(levels),
            'phase': None, 'sensitivity': None}
