# -*- coding: utf-8 -*-
"""
Text files of other measurement programs.

Loudspeaker and room measurement programs exchange their results in a few
plain text formats. This module reads and writes them, so that a
measurement made elsewhere can be processed with PyTTa and one made with
PyTTa can go to a crossover or simulation program:

    * FRD, a frequency response: one line for each frequency with the
      frequency in Hz, the magnitude in dB and the phase in degrees;
    * ZMA, an electrical impedance: the same with the magnitude in ohms;
    * the impulse response that REW (Room EQ Wizard) exports as text: a
      header of lines in the form "value // description" and then one
      sample on each line.

FRD and ZMA have no formal specification. The readers accept what the
programs in use write: comment lines that start with *, ;, #, " or //,
columns separated by spaces, tabs, commas or semicolons, and a missing
phase column. The export of a frequency response from REW is an FRD file
with a header of comment lines, and is read by `read_frd`.

The header of the REW impulse response was written from examples of it,
since the program does not publish a specification: the lines are found
by the words of their description, and an export of a version that words
them in another way raises an error instead of being misread. The binary
.pir files of ARTA are not read: their layout could not be confirmed.

Available functions:

    >>> pytta.exchange.read_frd(fileName)
    >>> pytta.exchange.write_frd(fileName, frequencies, response)
    >>> pytta.exchange.read_zma(fileName)
    >>> pytta.exchange.write_zma(fileName, frequencies, impedance)
    >>> pytta.exchange.read_rew_ir(fileName)
"""

import numpy as np

from pytta.classes import SignalObj


__all__ = ['read_frd', 'write_frd', 'read_zma', 'write_zma', 'read_rew_ir']

_COMMENTS = ('*', ';', '#', '"', '//')


def _signal_obj(signalType, time, samplingRate, comment):
    # The first argument is a string on purpose. SignalObj inspects the first
    # local variable of the calling frame, which may not be an array.
    return SignalObj(signalArray=time, domain='time',
                     samplingRate=samplingRate, signalType=signalType,
                     comment=comment)


def _table(fileName):
    # Rows of numbers of a text file, with the comment lines apart.
    rows, comments = [], []
    with open(fileName, 'r', errors='replace') as file:
        for line in file:
            line = line.strip()
            if not line:
                continue
            if line.startswith(_COMMENTS):
                comments.append(line)
                continue
            fields = line.replace(',', ' ').replace(';', ' ').split()
            try:
                rows.append([float(field) for field in fields[:3]])
            except ValueError:
                # A line of column titles, or other text.
                comments.append(line)
    if not rows:
        raise ValueError("No numbers were found in '%s'." % fileName)
    if len(set(len(row) for row in rows)) != 1 or len(rows[0]) < 2:
        raise ValueError("The lines of '%s' do not have the same number of "
                         "columns, at least two." % fileName)
    return np.array(rows), comments


def read_frd(fileName):
    """
    Read a frequency response from an FRD file.

    Parameters (default), (type):
    ------------------------------

        * fileName (), (str):
            path of the file;

    Return (type):
    --------------

        * data (dict):

            - 'frequency': frequencies, in Hz;
            - 'magnitude': magnitude, in dB;
            - 'phase': phase, in degrees, zero when the file has none;
            - 'response': the complex response,
              10^(magnitude / 20) exp(j phase);
            - 'comments': the comment lines of the file.
    """
    table, comments = _table(fileName)
    phase = table[:, 2] if table.shape[1] > 2 else np.zeros(table.shape[0])
    return {'frequency': table[:, 0], 'magnitude': table[:, 1],
            'phase': phase,
            'response': 10**(table[:, 1] / 20) * np.exp(1j * np.deg2rad(
                phase)),
            'comments': comments}


def read_zma(fileName):
    """
    Read an electrical impedance from a ZMA file.

    Parameters (default), (type):
    ------------------------------

        * fileName (), (str):
            path of the file;

    Return (type):
    --------------

        * data (dict):

            - 'frequency': frequencies, in Hz;
            - 'magnitude': magnitude of the impedance, in ohms;
            - 'phase': phase, in degrees, zero when the file has none;
            - 'impedance': the complex impedance, in ohms;
            - 'comments': the comment lines of the file.
    """
    table, comments = _table(fileName)
    phase = table[:, 2] if table.shape[1] > 2 else np.zeros(table.shape[0])
    return {'frequency': table[:, 0], 'magnitude': table[:, 1],
            'phase': phase,
            'impedance': table[:, 1] * np.exp(1j * np.deg2rad(phase)),
            'comments': comments}


def _write(fileName, frequencies, magnitude, phase, comment):
    frequencies = np.asarray(frequencies, dtype=float)
    if frequencies.ndim != 1 or frequencies.shape != magnitude.shape:
        raise ValueError("One value is needed for each frequency.")
    with open(fileName, 'w') as file:
        for line in str(comment).splitlines():
            file.write('* %s\n' % line)
        for row in zip(frequencies, magnitude, phase):
            file.write('%.6f\t%.6f\t%.4f\n' % row)


def write_frd(fileName, frequencies, response, comment=''):
    """
    Write a frequency response to an FRD file.

    Parameters (default), (type):
    ------------------------------

        * fileName (), (str):
            path of the file;

        * frequencies (), (array-like):
            frequencies, in Hz. The frequency 0 Hz, which has no level
            in dB, should be left out;

        * response (), (array-like):
            complex response at those frequencies, in linear units. Its
            magnitude is written in dB and its phase in degrees;

        * comment (''), (str):
            text for the top of the file, each line of it after a '*'.
    """
    response = np.asarray(response, dtype=complex)
    with np.errstate(divide='ignore'):
        magnitude = 20 * np.log10(np.abs(response))
    _write(fileName, frequencies, magnitude, np.rad2deg(np.angle(response)),
           comment)


def write_zma(fileName, frequencies, impedance, comment=''):
    """
    Write an electrical impedance to a ZMA file.

    Parameters (default), (type):
    ------------------------------

        * fileName (), (str):
            path of the file;

        * frequencies (), (array-like):
            frequencies, in Hz;

        * impedance (), (array-like):
            complex impedance at those frequencies, in ohms. Its
            magnitude is written in ohms and its phase in degrees;

        * comment (''), (str):
            text for the top of the file, each line of it after a '*'.
    """
    impedance = np.asarray(impedance, dtype=complex)
    _write(fileName, frequencies, np.abs(impedance),
           np.rad2deg(np.angle(impedance)), comment)


def read_rew_ir(fileName):
    """
    Read an impulse response exported as text by REW.

    The header has lines in the form "value // description". The sample
    interval is taken from the line whose description has the words
    "sample interval", and the start time and the peak value before
    normalisation from the lines with those words. The samples are the
    lines that hold one number and nothing else, after the header.

    Parameters (default), (type):
    ------------------------------

        * fileName (), (str):
            path of the file;

    Return (type):
    --------------

        * ir (SignalObj):
            the impulse response, as an energy signal with one channel.
            When the file says that the response is normalised and
            gives its peak before that, the samples are scaled back by
            that peak;

        * info (dict):
            'startTime': time of the first sample, in seconds, with the
            reference of the measurement at zero; 'peak': peak value
            before normalisation, or None; 'header': the lines of the
            header.
    """
    header, values, samples = [], {}, []
    with open(fileName, 'r', errors='replace') as file:
        for line in file:
            line = line.strip()
            if not line:
                continue
            if '//' in line:
                value, description = line.split('//', 1)
                header.append(line)
                try:
                    values[description.strip().lower()] = float(
                        value.strip())
                except ValueError:
                    pass
                continue
            try:
                samples.append(float(line))
            except ValueError:
                header.append(line)

    def find(words):
        for description, value in values.items():
            if words in description:
                return value
        return None

    interval = find('sample interval')
    if interval is None or interval <= 0:
        raise ValueError("No sample interval was found in the header of "
                         "'%s'. Is it an impulse response exported as "
                         "text by REW?" % fileName)
    if not samples:
        raise ValueError("No samples were found in '%s'." % fileName)
    samples = np.array(samples)
    peak = find('peak value')
    normalised = any('is normalised' in line.lower() for line in header)
    if normalised and peak:
        samples = samples * peak
    ir = _signal_obj('energy', samples, int(round(1 / interval)),
                     'Impulse response read from REW')
    return ir, {'startTime': find('start time') or 0., 'peak': peak,
                'header': header}
