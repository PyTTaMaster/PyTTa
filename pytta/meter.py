# -*- coding: utf-8 -*-
"""
Sound level meter that works block by block, for live monitoring and
long recordings, with a logger of noise events.

A measurement that lasts hours cannot be kept in memory as one signal. The
meter here takes the sound in blocks, as a sound card delivers it, and
keeps only its state: the frequency weighting filter, the Fast and Slow
time weightings, the running equivalent level, the maximum and the peak.
Feeding it a recording in blocks of any size gives the same levels as
processing it at once.

    * `LevelMeter`: frequency weighting A, C or Z, time weightings F and S
      (IEC 61672-1), equivalent level, maximum, peak and the percentile
      levels LN from the history of the Fast level;
    * `EventLogger`: finds the events in which the level stays above a
      threshold, and gives the start, the duration, the maximum level and
      the sound exposure level of each;
    * `SoundLevelMonitor`: a `Monitor` for `pytta.Streaming`, which feeds
      the blocks of a live stream to a meter and prints the levels;
    * `measure(duration)`: opens the default input device and returns the
      meter after the given time.

The weighting filters are digital versions, by the bilinear transform, of
the analogue responses of IEC 61672-1, whose pole frequencies were written
from the usual statement of that annex. Close to half the sampling rate
the bilinear transform bends the response: at 48 kHz the A-weighting is
within 0.1 dB up to 4 kHz and falls 1.2 dB short at 10 kHz, and the
C-weighting 0.6 dB short at 8 kHz. A higher sampling rate brings the
filters closer to the analogue responses. This does not
make an instrument of a class of the standard, which also depends on the
microphone and on the whole chain.

The classes that process blocks are tested with simulated signals. The
live functions (`SoundLevelMonitor` in a stream, and `measure`) were not
run with a sound card.

Available classes and functions:

    >>> pytta.meter.weighting_filter(samplingRate, weighting)
    >>> pytta.meter.LevelMeter(samplingRate, weighting, calibration)
    >>> pytta.meter.EventLogger(threshold, minDuration)
    >>> pytta.meter.SoundLevelMonitor(meter, logger)
    >>> pytta.meter.measure(duration)
"""

import numpy as np
import scipy.signal as ss

from pytta.classes.streaming import Monitor


__all__ = ['weighting_filter', 'LevelMeter', 'EventLogger',
           'SoundLevelMonitor', 'measure']

_TIME_CONSTANT = {'F': 0.125, 'S': 1.0}


def weighting_filter(samplingRate, weighting='A'):
    """
    Digital filter of a frequency weighting, as second-order sections.

    The analogue responses have double poles at 20.6 Hz and 12194 Hz,
    and the A-weighting also single poles at 107.7 Hz and 737.9 Hz, with
    the gain set to 0 dB at 1 kHz. They are taken to the sampling rate
    by the bilinear transform.

    Parameters (default), (type):
    ------------------------------

        * samplingRate (), (int):
            sampling rate, in Hz;

        * weighting ('A'), (str):
            'A', 'C' or 'Z' (no weighting);

    Return (type):
    --------------

        * sos (ndarray):
            second-order sections for `scipy.signal.sosfilt`.
    """
    if weighting == 'Z':
        return np.array([[1., 0., 0., 1., 0., 0.]])
    f1, f2, f3, f4 = 20.598997, 107.65265, 737.86223, 12194.217
    if weighting == 'A':
        zeros = [0., 0., 0., 0.]
        poles = [-2 * np.pi * f for f in (f1, f1, f2, f3, f4, f4)]
    elif weighting == 'C':
        zeros = [0., 0.]
        poles = [-2 * np.pi * f for f in (f1, f1, f4, f4)]
    else:
        raise ValueError("'weighting' is 'A', 'C' or 'Z'.")
    reference = 2j * np.pi * 1000.
    gain = 1 / abs(np.prod(reference - np.array(zeros))
                   / np.prod(reference - np.array(poles)))
    z, p, k = ss.bilinear_zpk(zeros, poles, gain, samplingRate)
    return ss.zpk2sos(z, p, k)


class LevelMeter(object):
    """
    Sound level meter that is fed block by block.

    Parameters (default), (type):
    ------------------------------

        * samplingRate (), (int):
            sampling rate of the blocks, in Hz;

        * weighting ('A'), (str):
            frequency weighting: 'A', 'C' or 'Z';

        * calibration (1.), (float):
            factor that takes the samples to pascals, e.g. from a
            recording of a sound calibrator;

        * reference (2e-5), (float):
            reference of the levels, in pascals;

    After each block, the attributes hold:

        * fast, slow: level with the F and S time weightings at the end
          of the block, in dB;
        * leq: equivalent level since the start or the last `reset`;
        * maximum: highest Fast level so far;
        * peak: level of the highest absolute value of the weighted
          signal so far;
        * duration: time measured, in seconds;
        * history: the Fast level at the end of every block, and
          `historyTimes` their instants.
    """

    def __init__(self, samplingRate, weighting='A', calibration=1.,
                 reference=2e-5):
        self.samplingRate = int(samplingRate)
        self.weighting = weighting
        self.calibration = float(calibration)
        self.reference = float(reference)
        self._sos = weighting_filter(self.samplingRate, weighting)
        self._decay = {key: np.exp(-1 / (self.samplingRate * tau))
                       for key, tau in _TIME_CONSTANT.items()}
        self.reset()

    def reset(self):
        """Start the measurement again: levels, history and filters."""
        self._filterState = np.zeros((self._sos.shape[0], 2))
        self._meanSquare = {'F': 0., 'S': 0.}
        self._energy = 0.
        self._numSamples = 0
        self._peakValue = 0.
        self._maxSquare = 0.
        self._history, self._historyTimes = [], []

    def _level(self, meanSquare):
        with np.errstate(divide='ignore'):
            return float(10 * np.log10(meanSquare / self.reference**2))

    def process(self, block):
        """
        Take the next block of samples, one channel.

        Return (type):
        --------------

            * levels (dict):
                'time', the end of the block in seconds; 'fast',
                'slow', 'leq', 'maximum' and 'peak', in dB; 'energy',
                the sum of the squared weighted pressure in the block
                times the sample interval, in Pa2 s, from which the
                sound exposure of an event is added up.
        """
        x = np.squeeze(np.asarray(block, dtype=float)) * self.calibration
        if x.ndim != 1:
            raise ValueError("A block must have one channel.")
        if x.size == 0:
            return self.levels
        weighted, self._filterState = ss.sosfilt(self._sos, x,
                                                 zi=self._filterState)
        squared = weighted**2
        for key, decay in self._decay.items():
            smoothed, state = ss.lfilter(
                [1 - decay], [1, -decay], squared,
                zi=[decay * self._meanSquare[key]])
            self._meanSquare[key] = float(smoothed[-1])
            if key == 'F':
                self._maxSquare = max(self._maxSquare,
                                      float(np.max(smoothed)))
        self._blockEnergy = float(np.sum(squared)) / self.samplingRate
        self._energy += float(np.sum(squared))
        self._numSamples += x.size
        self._peakValue = max(self._peakValue,
                              float(np.max(np.abs(weighted))))
        self._history.append(self.fast)
        self._historyTimes.append(self.duration)
        return self.levels

    @property
    def levels(self):
        """The levels at the end of the last block, as in `process`."""
        return {'time': self.duration, 'fast': self.fast, 'slow': self.slow,
                'leq': self.leq, 'maximum': self.maximum, 'peak': self.peak,
                'energy': getattr(self, '_blockEnergy', 0.)}

    @property
    def duration(self):
        return self._numSamples / self.samplingRate

    @property
    def fast(self):
        return self._level(self._meanSquare['F'])

    @property
    def slow(self):
        return self._level(self._meanSquare['S'])

    @property
    def leq(self):
        if self._numSamples == 0:
            return -np.inf
        return self._level(self._energy / self._numSamples)

    @property
    def maximum(self):
        return self._level(self._maxSquare)

    @property
    def peak(self):
        return self._level(self._peakValue**2)

    @property
    def history(self):
        return np.array(self._history)

    @property
    def historyTimes(self):
        return np.array(self._historyTimes)

    def percentile(self, N):
        """
        Percentile level LN: the level exceeded during N percent of the
        time, from the Fast level at the end of every block. L10 is
        close to the loud moments and L90 to the background.
        """
        if not self._history:
            return np.nan
        finite = self.history[np.isfinite(self.history)]
        return float(np.percentile(finite, 100 - N)) if finite.size \
            else np.nan


class EventLogger(object):
    """
    Finds noise events in the levels that a `LevelMeter` gives.

    An event starts when the Fast level goes above the threshold and
    ends when it has stayed below it for `holdTime`. It is kept when it
    lasted at least `minDuration`.

    Parameters (default), (type):
    ------------------------------

        * threshold (), (float):
            level that starts an event, in dB;

        * minDuration (1.), (float):
            shortest event that is kept, in seconds;

        * holdTime (0.5), (float):
            time below the threshold that ends an event, in seconds,
            so that a short dip does not split one event in two;

    The list `events` holds a dict for each event, with 'start', 'end'
    and 'duration' in seconds, 'maximum', the highest Fast level, and
    'sel', the sound exposure level, 10 lg of the sound exposure of the
    event over (reference^2 x 1 s), in dB.
    """

    def __init__(self, threshold, minDuration=1., holdTime=0.5,
                 reference=2e-5):
        self.threshold = float(threshold)
        self.minDuration = float(minDuration)
        self.holdTime = float(holdTime)
        self.reference = float(reference)
        self.events = []
        self._current = None
        self._lastTime = 0.

    def update(self, levels):
        """
        Take the dict that `LevelMeter.process` returned for a block.
        Returns the event that this block closed, or None.
        """
        time, level = levels['time'], levels['fast']
        closed = None
        if level > self.threshold:
            if self._current is None:
                self._current = {'start': self._lastTime, 'maximum': level,
                                 'exposure': 0., 'dip': 0.}
            event = self._current
            # A dip that did not end the event belongs to it.
            event['exposure'] += event['dip'] + levels['energy']
            event['dip'] = 0.
            event['maximum'] = max(event['maximum'], level)
            event['lastAbove'] = time
        elif self._current is not None:
            self._current['dip'] += levels['energy']
            if time - self._current['lastAbove'] >= self.holdTime:
                closed = self._close()
        self._lastTime = time
        return closed

    def _close(self):
        event, self._current = self._current, None
        duration = event['lastAbove'] - event['start']
        if duration < self.minDuration:
            return None
        with np.errstate(divide='ignore'):
            sel = float(10 * np.log10(event['exposure']
                                      / self.reference**2))
        kept = {'start': event['start'], 'end': event['lastAbove'],
                'duration': duration, 'maximum': event['maximum'],
                'sel': sel}
        self.events.append(kept)
        return kept

    def finish(self):
        """Close an event that is still open at the end of the
        measurement. Returns it, or None."""
        return self._close() if self._current is not None else None


class SoundLevelMonitor(Monitor):
    """
    Monitor that feeds the input of a `pytta.Streaming` to a level meter.

        >>> meter = pytta.meter.LevelMeter(44100, 'A', calibration)
        >>> monitor = pytta.meter.SoundLevelMonitor(meter)
        >>> stream.set_monitoring(monitor)

    Parameters (default), (type):
    ------------------------------

        * meter (), (LevelMeter):
            the meter, whose sampling rate is that of the stream;

        * logger (None), (EventLogger):
            an event logger to feed with the levels;

        * channel (0), (int):
            input channel that is measured;

        * display (True), (bool):
            print the levels on one line, 8 times a second.
    """

    def __init__(self, meter, logger=None, channel=0, display=True):
        self.meter, self.logger = meter, logger
        self.channel, self.display = int(channel), bool(display)
        self.samplingRate = meter.samplingRate
        self.numSamples = max(meter.samplingRate // 8, 1)
        self.loopDuration = self.numSamples / self.samplingRate
        self._sinceDisplay = 0

    def setup(self):
        self._sinceDisplay = 0

    def callback(self, frames, indata, outdata=None):
        if indata is None:
            return
        block = np.asarray(indata)
        block = block[:frames, self.channel] if block.ndim > 1 \
            else block[:frames]
        levels = self.meter.process(block)
        if self.logger is not None:
            self.logger.update(levels)
        self._sinceDisplay += frames
        if self.display and self._sinceDisplay >= self.numSamples:
            self._sinceDisplay = 0
            name = self.meter.weighting
            print('\r\tL%sF %6.1f dB   L%seq %6.1f dB   L%sFmax %6.1f dB   '
                  '%7.1f s' % (name, levels['fast'], name, levels['leq'],
                               name, levels['maximum'], levels['time']),
                  end='\r')

    def tear_down(self):
        if self.logger is not None:
            self.logger.finish()
        if self.display:
            print()


def measure(duration, samplingRate=44100, weighting='A', calibration=1.,
            threshold=None, device=None, channel=0, display=True):
    """
    Measure the sound level at the default input device for a time.

    Parameters (default), (type):
    ------------------------------

        * duration (), (float):
            time to measure, in seconds;

        * samplingRate (44100), (int):
            sampling rate, in Hz;

        * weighting ('A'), (str):
            frequency weighting: 'A', 'C' or 'Z';

        * calibration (1.), (float):
            factor that takes the samples to pascals;

        * threshold (None), (float):
            level above which events are logged, in dB. None logs no
            events;

        * device (None), (int | str):
            input device, as `sounddevice` names it. None takes the
            default;

        * channel (0), (int):
            input channel that is measured;

        * display (True), (bool):
            print the levels while measuring;

    Return (type):
    --------------

        * meter (LevelMeter):
            the meter, with its levels, history and percentiles;

        * events (list):
            the events logged, empty without a threshold.
    """
    import sounddevice
    meter = LevelMeter(samplingRate, weighting, calibration)
    logger = EventLogger(threshold) if threshold is not None else None
    monitor = SoundLevelMonitor(meter, logger, 0, display)
    monitor.setup()
    with sounddevice.InputStream(samplerate=samplingRate, device=device,
                                 channels=channel + 1, callback=lambda
                                 indata, frames, time, status:
                                 monitor.callback(frames,
                                                  indata[:, [channel]])):
        sounddevice.sleep(int(duration * 1000))
    monitor.tear_down()
    return meter, (logger.events if logger is not None else [])
