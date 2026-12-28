# -*- coding: utf-8 -*-
"""
Frequency response from noisy measurements: the H1, H2 and Hv estimators,
the coherence, and how far the result can be trusted.

With an excitation that is not repeated exactly, such as noise, music or
an operating machine, the frequency response between two signals x and y
is estimated from their averaged spectra:

    * H1 = Gxy / Gxx is not biased by noise added at the output, and is
      too low by the factor of the coherence when the noise is at the
      input;
    * H2 = Gyy / Gyx is not biased by noise at the input, and is too
      high when the noise is at the output;
    * Hv, the total least squares estimator, lies between the two and
      is for noise of the same size on both.

The coherence, |Gxy|^2 / (Gxx Gyy), is 1 where the output is fully
explained by the input through a linear system, and falls with noise,
with nonlinearity and with a delay that the analysis window does not
hold. From it and from the number of averages comes the random error of
the estimate (Bendat and Piersol):

    relative error of |H|  ~  (1 - g2)^(1/2) / (|g| (2 nd)^(1/2))

which is also the standard deviation of the phase in radians. Turned
around, it says how many averages a measurement needs.

Reference:

    * J. S. Bendat, A. G. Piersol, "Random data: analysis and measurement
      procedures", 4th ed., Wiley, 2010.

Available functions:

    >>> pytta.frf.transfer_function(x, y, samplingRate)
    >>> pytta.frf.random_error(coherence, numAverages)
    >>> pytta.frf.averages_needed(coherence, error)
"""

import numpy as np
import scipy.signal as ss


__all__ = ['transfer_function', 'random_error', 'averages_needed']


def _channel(signal, samplingRate):
    if hasattr(signal, 'timeSignal'):
        samplingRate = signal.samplingRate
        signal = signal.timeSignal
    x = np.squeeze(np.asarray(signal, dtype=float))
    if x.ndim != 1:
        raise ValueError("Each signal must have one channel.")
    return x, samplingRate


def random_error(coherence, numAverages):
    """
    Normalized random error of the magnitude of a frequency response
    estimate, which is also the standard deviation of its phase in
    radians: (1 - g2)^(1/2) / (|g| (2 nd)^(1/2)).

    Parameters (default), (type):
    ------------------------------

        * coherence (), (array-like):
            coherence g2, from 0 to 1;

        * numAverages (), (float):
            number nd of independent averages;

    Return (type):
    --------------

        * error (ndarray):
            standard deviation of |H| over |H|. Twice it is close to the
            half-width of a 95 % interval. 0.05 is 0.4 dB.
    """
    g2 = np.asarray(coherence, dtype=float)
    with np.errstate(divide='ignore', invalid='ignore'):
        return np.sqrt((1 - g2) / (2 * numAverages * g2))


def averages_needed(coherence, error=0.05):
    """
    Number of independent averages for a wanted random error of the
    magnitude: nd = (1 - g2) / (2 g2 error^2), rounded up. A coherence
    of 0.9 needs 23 averages for 5 %, and one of 0.5 needs 200.
    """
    g2 = np.asarray(coherence, dtype=float)
    with np.errstate(divide='ignore'):
        return np.ceil(np.round((1 - g2) / (2 * g2 * error**2), 9))


def transfer_function(x, y, samplingRate=None, numSamples=4096,
                      overlap=0.5, window='hann', estimator='H1'):
    """
    Frequency response between two signals, with its coherence and its
    random error.

    The spectra are averaged over blocks of `numSamples` samples by the
    method of Welch.

    Parameters (default), (type):
    ------------------------------

        * x (), (SignalObj | ndarray):
            input of the system, one channel;

        * y (), (SignalObj | ndarray):
            output of the system, one channel, with the same length;

        * samplingRate (None), (int):
            sampling rate of arrays. Not used with SignalObj;

        * numSamples (4096), (int):
            length of each block. It sets the frequency resolution,
            samplingRate / numSamples, and has to be several times
            longer than the impulse response of the system, or the
            coherence falls and the response is biased;

        * overlap (0.5), (float):
            overlap of consecutive blocks, as a fraction of their
            length;

        * window ('hann'), (str):
            window of each block;

        * estimator ('H1'), (str):
            'H1', 'H2' or 'Hv';

    Return (type):
    --------------

        * result (dict):

            - 'frequency': frequencies, in Hz;
            - 'H': complex frequency response y / x;
            - 'coherence': coherence, from 0 to 1;
            - 'error': random error of |H| over |H|, also the standard
              deviation of the phase in radians;
            - 'numAverages': number of independent averages taken for
              the error. It is the number of blocks that fit without
              overlap: blocks that overlap by half with a Hann window
              are not independent, and add about 60 % to it, which is
              left out, so the error is a little on the safe side.
    """
    x, samplingRate = _channel(x, samplingRate)
    y, samplingRate2 = _channel(y, samplingRate)
    if samplingRate is None:
        samplingRate = samplingRate2
    if samplingRate is None:
        raise ValueError("Arrays need their 'samplingRate'.")
    if x.size != y.size:
        raise ValueError("The two signals must have the same length.")
    if x.size < numSamples:
        raise ValueError("The signals are shorter than one block.")
    if estimator not in ('H1', 'H2', 'Hv'):
        raise ValueError("'estimator' is 'H1', 'H2' or 'Hv'.")
    arguments = dict(fs=samplingRate, window=window, nperseg=numSamples,
                     noverlap=int(overlap * numSamples))
    frequency, Gxx = ss.welch(x, **arguments)
    _, Gyy = ss.welch(y, **arguments)
    _, Gxy = ss.csd(x, y, **arguments)
    with np.errstate(divide='ignore', invalid='ignore'):
        coherence = np.abs(Gxy)**2 / (Gxx * Gyy)
        if estimator == 'H1':
            H = Gxy / Gxx
        elif estimator == 'H2':
            H = Gyy / np.conj(Gxy)
        else:
            # Total least squares, for equal noise on input and output.
            H = (Gyy - Gxx + np.sqrt((Gxx - Gyy)**2 + 4 * np.abs(Gxy)**2)) \
                / (2 * np.conj(Gxy))
    numAverages = x.size // numSamples
    return {'frequency': frequency, 'H': H, 'coherence': coherence,
            'error': random_error(coherence, numAverages),
            'numAverages': numAverages}
