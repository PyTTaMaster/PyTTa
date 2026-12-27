# -*- coding: utf-8 -*-
"""
Conversion between PyTTa objects and the signals of other Python packages.

pyfar (https://pyfar.org) is imported when a function is called, so PyTTa
does not depend on it.

Both packages keep the time signal, and that is what is converted. The
spectrum is computed again on the other side with the normalization of that
package, which is why the PyTTa signal type and the pyfar FFT normalization
are mapped to each other:

    ==============  ====================================
    PyTTa           pyfar
    ==============  ====================================
    'energy'        'none'
    'power'         'rms' (and any other normalization)
    ==============  ====================================

What does not cross:

    * pyfar has no channel names, units, calibration factors or coordinates.
      The time signal of a calibrated SignalObj is already in its unit, so
      the values are right, and the unit has to be kept by the user;
    * a SignalObj is stored in single precision, so a pyfar signal loses
      precision on the way in;
    * the frequency limits (freqMin, freqMax) exist only in PyTTa.

Available functions:

    >>> pytta.interop.to_pyfar(signal)
    >>> pytta.interop.from_pyfar(signal)
"""

import numpy as np

from pytta.classes import SignalObj, ImpulsiveResponse


__all__ = ['to_pyfar', 'from_pyfar']


def _pyfar():
    try:
        import pyfar
    except ImportError as error:
        raise ImportError("pytta.interop needs pyfar, which is installed "
                          "with 'pip install pyfar'.") from error
    return pyfar


def _signal_obj(signalType, time, samplingRate, comment, kwargs):
    # The first argument is a string on purpose. SignalObj inspects the first
    # local variable of the calling frame, which may not be an array.
    return SignalObj(signalArray=time, domain='time',
                     samplingRate=samplingRate, signalType=signalType,
                     comment=comment, **kwargs)


def to_pyfar(signal):
    """
    Convert a SignalObj or an ImpulsiveResponse to a pyfar.Signal.

    The channels of the SignalObj become the channel dimension of the pyfar
    signal, whose time data has the shape (numChannels, numSamples). An
    ImpulsiveResponse is converted through its impulse response.

    Parameters (default), (type):
    ------------------------------

        * signal (), (SignalObj | ImpulsiveResponse):
            signal to convert;

    Return (type):
    --------------

        * out (pyfar.Signal):
            signal with the same samples, sampling rate and comment, and
            with fft_norm 'rms' for a power signal or 'none' for an energy
            signal.
    """
    pyfar = _pyfar()
    if isinstance(signal, ImpulsiveResponse):
        signal = signal.systemSignal
    if not isinstance(signal, SignalObj):
        raise TypeError("'signal' must be a SignalObj or an "
                        "ImpulsiveResponse.")
    norm = 'rms' if signal.signalType == 'power' else 'none'
    return pyfar.Signal(np.array(signal.timeSignal.T, dtype=float),
                        signal.samplingRate, domain='time', fft_norm=norm,
                        comment=signal.comment)


def from_pyfar(signal, **kwargs):
    """
    Convert a pyfar.Signal to a SignalObj.

    A pyfar signal may have channels in several dimensions. They are
    flattened in C order, the last channel index running fastest, so that a
    channel shape (2, 3) gives 6 channels and its channel [1, 1] is the
    channel of index 4.

    Parameters (default), (type):
    ------------------------------

        * signal (), (pyfar.Signal):
            real signal to convert. pyfar.TimeData and pyfar.FrequencyData
            have no sampling rate and are not accepted;

        * kwargs:
            passed to SignalObj, e.g. freqMin and freqMax.

    Return (type):
    --------------

        * out (SignalObj):
            signal with the same samples, sampling rate and comment. The
            signal type is 'energy' when fft_norm is 'none' and 'power'
            otherwise.
    """
    pyfar = _pyfar()
    if not isinstance(signal, pyfar.Signal):
        raise TypeError("'signal' must be a pyfar.Signal.")
    if getattr(signal, 'complex', False):
        raise ValueError("A SignalObj holds real signals, and 'signal' is "
                         "complex.")
    time = np.asarray(signal.time).reshape(-1, signal.n_samples).T
    if time.shape[1] > time.shape[0]:
        raise ValueError("A SignalObj takes its longest dimension as time, "
                         "so it cannot hold a signal with more channels (%d) "
                         "than samples (%d)." % time.shape[::-1])
    signalType = 'energy' if signal.fft_norm == 'none' else 'power'
    return _signal_obj(signalType, time, signal.sampling_rate,
                       signal.comment, kwargs)
