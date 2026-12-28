# -*- coding: utf-8 -*-
"""
Latency and clock drift between what was played and what was recorded.

A measurement chain delays the signal by a latency: the buffers of the
sound card, the converters and the path through the air. When the player
and the recorder are two devices, each with its own clock, the delay also
grows or shrinks along the recording, because the two clocks do not run
at exactly the same rate. Crystal oscillators differ by some tens of
parts per million, so over one minute a drift of 50 ppm is 3 ms, which
is 132 samples at 44.1 kHz. A long sweep deconvolved with that drift
gives a smeared impulse response, and a time average loses its high
frequencies.

The delay is taken from the peak of the cross-correlation, refined below
one sample with a cubic spline through the peak. The drift is the slope of
the delay measured block by block along the recording:

    delay(t) = latency + drift * t

Available functions:

    >>> pytta.latency.delay(reference, recorded, samplingRate)
    >>> pytta.latency.clock_drift(reference, recorded, samplingRate)
    >>> pytta.latency.correct_drift(recorded, drift)
"""

import numpy as np
import scipy.signal as ss
from scipy.interpolate import CubicSpline

from pytta.classes import SignalObj


__all__ = ['delay', 'clock_drift', 'correct_drift']


def _signal_obj(signalType, time, samplingRate, comment):
    # The first argument is a string on purpose. SignalObj inspects the first
    # local variable of the calling frame, which may not be an array.
    return SignalObj(signalArray=time, domain='time',
                     samplingRate=samplingRate, signalType=signalType,
                     comment=comment)


def _channel(signal, samplingRate):
    if hasattr(signal, 'timeSignal'):
        samplingRate = signal.samplingRate
        signal = signal.timeSignal
    x = np.squeeze(np.asarray(signal, dtype=float))
    if x.ndim != 1:
        raise ValueError("Each signal must have one channel.")
    return x, samplingRate


def _lag(block, segment, maxLag):
    # 'segment' starts maxLag samples before the place of 'block'.
    correlation = ss.correlate(segment, block, mode='valid')
    peak = int(np.argmax(correlation))
    lag = float(peak - maxLag)
    if 4 <= peak < correlation.size - 4:
        # A cubic spline through the nine samples around the peak. A
        # parabola through three is biased towards the whole sample.
        spline = CubicSpline(np.arange(-4, 5),
                             correlation[peak - 4:peak + 5])
        fine = np.linspace(-1., 1., 401)
        lag += fine[np.argmax(spline(fine))]
    return lag


def _segment(recorded, start, length, maxLag):
    segment = np.zeros(length + 2 * maxLag)
    first = start - maxLag
    low, high = max(first, 0), min(first + segment.size, recorded.size)
    if high > low:
        segment[low - first:high - first] = recorded[low:high]
    return segment


def delay(reference, recorded, samplingRate=None, maxDelay=1.):
    """
    Delay of a recording with respect to the signal that was played.

    Parameters (default), (type):
    ------------------------------

        * reference (), (SignalObj | ndarray):
            signal that was played, one channel. Broadband signals,
            such as noise, a sweep or music, give a sharp peak. A pure
            tone does not have a single delay;

        * recorded (), (SignalObj | ndarray):
            signal that was recorded, one channel;

        * samplingRate (None), (int):
            sampling rate of arrays. Not used with SignalObj;

        * maxDelay (1.), (float):
            largest delay searched, to both sides, in seconds;

    Return (type):
    --------------

        * seconds (float):
            delay in seconds, positive when the recording is late. It
            is refined below one sample, to about 0.05 sample with a
            clean broadband signal.
    """
    x, samplingRate = _channel(reference, samplingRate)
    y, other = _channel(recorded, samplingRate)
    samplingRate = samplingRate or other
    if samplingRate is None:
        raise ValueError("Arrays need their 'samplingRate'.")
    maxLag = int(round(maxDelay * samplingRate))
    return _lag(x, _segment(y, 0, x.size, maxLag), maxLag) / samplingRate


def clock_drift(reference, recorded, samplingRate=None, blockLength=0.5,
                maxDelay=1.):
    """
    Latency and clock drift of a recording, from the delay measured
    block by block along it.

    Parameters (default), (type):
    ------------------------------

        * reference (), (SignalObj | ndarray):
            signal that was played, one channel, broadband along its
            whole length;

        * recorded (), (SignalObj | ndarray):
            signal that was recorded, one channel;

        * samplingRate (None), (int):
            sampling rate of arrays. Not used with SignalObj;

        * blockLength (0.5), (float):
            length of each block, in seconds. The drift inside a block
            smears its correlation peak, so long blocks are not better;

        * maxDelay (1.), (float):
            largest delay searched in each block, to both sides, in
            seconds. It has to hold the latency plus the drift
            accumulated at the end of the recording;

    Return (type):
    --------------

        * result (dict):

            - 'latency': delay at the start of the recording, in
              seconds;
            - 'drift': rate of growth of the delay, in parts per
              million. Positive when the recorder took more samples
              than the player sent in the same time, that is, when its
              clock is the faster one;
            - 'time': centre of each block, in seconds;
            - 'delay': delay of each block, in seconds;
            - 'residual': rms distance of the delays from the fitted
              line, in samples. A value well above 0.1 says that the
              delay does not grow steadily, or that some block has
              too little signal.
    """
    x, samplingRate = _channel(reference, samplingRate)
    y, other = _channel(recorded, samplingRate)
    samplingRate = samplingRate or other
    if samplingRate is None:
        raise ValueError("Arrays need their 'samplingRate'.")
    length = int(round(blockLength * samplingRate))
    maxLag = int(round(maxDelay * samplingRate))
    starts = np.arange(0, x.size - length + 1, length)
    if starts.size < 3:
        raise ValueError("The reference must hold at least 3 blocks.")
    lags = np.array([_lag(x[start:start + length],
                          _segment(y, start, length, maxLag), maxLag)
                     for start in starts])
    time = (starts + length / 2) / samplingRate
    slope, intercept = np.polyfit(time, lags / samplingRate, 1)
    residual = lags - (intercept + slope * time) * samplingRate
    return {'latency': float(intercept), 'drift': float(slope * 1e6),
            'time': time, 'delay': lags / samplingRate,
            'residual': float(np.sqrt(np.mean(residual**2)))}


def correct_drift(recorded, drift, samplingRate=None):
    """
    Take the clock drift out of a recording, by resampling it to the
    clock of the player.

    The recording is resampled in the frequency domain to the closest
    whole number of samples, so the drift that remains accumulates to
    at most half a sample at the end. The latency stays. The signal is
    treated as periodic, which leaves an error at its two ends when it
    does not start and end in silence.

    Parameters (default), (type):
    ------------------------------

        * recorded (), (SignalObj | ndarray):
            recording, one channel;

        * drift (), (float):
            drift from `clock_drift`, in parts per million;

        * samplingRate (None), (int):
            not used with arrays;

    Return (type):
    --------------

        * corrected (SignalObj | ndarray):
            recording on the clock of the player, of the same type as
            the one given, with numSamples / (1 + drift) samples.
    """
    y, samplingRate = _channel(recorded, samplingRate)
    numSamples = int(round(y.size / (1 + drift * 1e-6)))
    corrected = ss.resample(y, numSamples)
    if hasattr(recorded, 'timeSignal'):
        return _signal_obj(recorded.signalType, corrected, samplingRate,
                           'Clock drift of %.1f ppm corrected' % drift)
    return corrected
