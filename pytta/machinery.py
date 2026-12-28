# -*- coding: utf-8 -*-
"""
Vibration and noise of rotating machines.

What a rotating machine emits is tied to its shaft: unbalance at once
per turn, misalignment at twice, gear meshing at the number of teeth,
blades at their number. These are the orders, multiples of the
rotational frequency, and they move along frequency when the speed
changes, which blurs an ordinary spectrum.

    * `speed_from_tacho` turns the pulses of a tachometer into the
      speed along time;
    * `order_track` resamples the signal at equal steps of shaft angle
      in place of equal steps of time. In that signal each order is a
      steady sine whatever the speed did, and its spectrum, by
      `order_spectrum`, has one sharp line for each order;
    * `speed_map` is the spectrum along the speed, the waterfall of a
      run-up, on which orders are slanted lines and resonances of the
      structure are vertical ones: the Campbell diagram;
    * a damaged rolling bearing gives a short impact each time a
      rolling element passes the damage. The impacts ring a resonance
      of the housing at some kilohertz, and their rate, some tens or
      hundreds of hertz, is a line far too weak to see in the spectrum,
      under the orders of the shaft. `envelope_spectrum`
      takes the envelope of the band of the resonance and its spectrum,
      where the rate appears, and `bearing_frequencies` gives the rates
      of a bearing from its geometry.

Reference for the bearing frequencies and the envelope analysis:
R. B. Randall, in "Springer handbook of acoustics", chapter on machinery
diagnostics. They assume no slip; real bearings slip by 1 to 2 %.

Available functions and window:

    >>> pytta.machinery.speed_from_tacho(tacho, samplingRate)
    >>> pytta.machinery.order_track(signal, samplingRate, speed)
    >>> pytta.machinery.order_spectrum(tracked, samplesPerRev)
    >>> pytta.machinery.speed_map(signal, samplingRate, speed)
    >>> pytta.machinery.bearing_frequencies(shaftFrequency, numElements,
    ...                                     elementDiameter, pitchDiameter)
    >>> pytta.machinery.envelope_spectrum(signal, samplingRate, band)
    >>> pytta.machinery.MachineryPanel()
"""

import numpy as np
import scipy.signal as ss

from .edu._demo import Demo


__all__ = ['speed_from_tacho', 'order_track', 'order_spectrum',
           'speed_map', 'bearing_frequencies', 'envelope_spectrum',
           'MachineryPanel']


def speed_from_tacho(tacho, samplingRate, pulsesPerRev=1, threshold=None):
    """
    Rotational speed from the signal of a tachometer.

    Parameters (default), (type):
    ------------------------------

        * tacho (), (array-like):
            tachometer signal, with one rising edge for each pulse;

        * samplingRate (), (int):
            sampling rate, in Hz;

        * pulsesPerRev (1), (int):
            pulses for each turn of the shaft;

        * threshold (None), (float):
            level that an edge crosses. None takes the middle between
            the lowest and the highest values;

    Return (type):
    --------------

        * time (ndarray):
            instant in the middle of each pair of pulses, in seconds;

        * speed (ndarray):
            rotational frequency of the shaft there, in Hz (turns per
            second). Times 60 it is in rpm.
    """
    tacho = np.asarray(tacho, dtype=float)
    if threshold is None:
        threshold = 0.5 * (np.min(tacho) + np.max(tacho))
    above = tacho >= threshold
    edges = np.flatnonzero(~above[:-1] & above[1:])
    if edges.size < 2:
        raise ValueError("Fewer than two pulses were found.")
    # The crossing between two samples, by linear interpolation.
    fraction = (threshold - tacho[edges]) / (tacho[edges + 1] - tacho[edges])
    instants = (edges + fraction) / samplingRate
    return (0.5 * (instants[1:] + instants[:-1]),
            1 / (pulsesPerRev * np.diff(instants)))


def _angle(samplingRate, numSamples, speed, speedTime):
    time = np.arange(numSamples) / samplingRate
    if np.ndim(speed) == 0:
        rate = np.full(numSamples, float(speed))
    elif speedTime is None:
        rate = np.asarray(speed, dtype=float)
        if rate.size != numSamples:
            raise ValueError("Without 'speedTime' the speed needs one "
                             "value for each sample.")
    else:
        rate = np.interp(time, speedTime, speed)
    # Turns of the shaft since the first sample.
    return time, rate, np.concatenate([[0.], np.cumsum(
        0.5 * (rate[1:] + rate[:-1])) / samplingRate])


def order_track(signal, samplingRate, speed, speedTime=None,
                samplesPerRev=64):
    """
    Resample a signal at equal steps of shaft angle.

    Parameters (default), (type):
    ------------------------------

        * signal (), (array-like):
            vibration or sound, one channel;

        * samplingRate (), (int):
            sampling rate, in Hz;

        * speed (), (float | array-like):
            rotational frequency of the shaft, in Hz: one value, one
            for each sample, or the values at `speedTime`, e.g. from
            `speed_from_tacho`;

        * speedTime (None), (array-like):
            instants of the speed values, in seconds;

        * samplesPerRev (64), (int):
            samples for each turn. Orders up to half of it are kept;
            it has to stay below the samples that one turn has at the
            highest speed, or the signal is aliased;

    Return (type):
    --------------

        * tracked (ndarray):
            signal at angles 0, 1 / samplesPerRev, ... turns, over the
            whole turns that the recording holds.
    """
    signal = np.asarray(signal, dtype=float)
    _, _, turns = _angle(samplingRate, signal.size, speed, speedTime)
    wanted = np.arange(int(np.floor(turns[-1])) * samplesPerRev) \
        / samplesPerRev
    return np.interp(wanted, turns, signal)


def order_spectrum(tracked, samplesPerRev=64):
    """
    Spectrum of an angle-domain signal from `order_track`, along the
    order.

    Return (type):
    --------------

        * order (ndarray):
            orders, multiples of the rotational frequency;

        * amplitude (ndarray):
            amplitude of each line, so that an order of amplitude 1
            reads 1 when it falls on a line, which a whole order does.
    """
    tracked = np.asarray(tracked, dtype=float)
    turns = tracked.size // samplesPerRev
    tracked = tracked[:turns * samplesPerRev]
    amplitude = 2 * np.abs(np.fft.rfft(tracked)) / tracked.size
    return np.fft.rfftfreq(tracked.size, 1 / samplesPerRev), amplitude


def speed_map(signal, samplingRate, speed, speedTime=None, numSamples=1024,
              overlap=0.75):
    """
    Spectrum of a signal along the speed of the machine: the data of a
    Campbell diagram.

    Parameters (default), (type):
    ------------------------------

        * signal, samplingRate, speed, speedTime:
            as in `order_track`;

        * numSamples (1024), (int):
            length of each block;

        * overlap (0.75), (float):
            overlap of consecutive blocks, as a fraction;

    Return (type):
    --------------

        * frequency (ndarray):
            frequencies, in Hz;

        * blockSpeed (ndarray):
            rotational frequency in the middle of each block, in Hz;

        * amplitude (ndarray):
            (frequencies, blocks), with a Hann window, scaled so that a
            steady sine of amplitude 1 reads 1.
    """
    signal = np.asarray(signal, dtype=float)
    time, rate, _ = _angle(samplingRate, signal.size, speed, speedTime)
    frequency, blockTime, spectrum = ss.stft(
        signal, samplingRate, window='hann', nperseg=numSamples,
        noverlap=int(overlap * numSamples), boundary=None, padded=False)
    return frequency, np.interp(blockTime, time, rate), 2 * np.abs(spectrum)


def bearing_frequencies(shaftFrequency, numElements, elementDiameter,
                        pitchDiameter, contactAngle=0.):
    """
    Fault frequencies of a rolling bearing with a fixed outer race.

    Parameters (default), (type):
    ------------------------------

        * shaftFrequency (), (float):
            rotational frequency of the shaft f_r, in Hz;

        * numElements (), (int):
            number n of balls or rollers;

        * elementDiameter (), (float), pitchDiameter (), (float):
            diameter d of a rolling element and pitch diameter D of the
            bearing, in the same unit;

        * contactAngle (0.), (float):
            contact angle, in degrees;

    Return (type):
    --------------

        * frequencies (dict):
            in Hz:

            - 'BPFO', ball pass frequency of the outer race,
              (n f_r / 2)(1 - (d / D) cos(phi));
            - 'BPFI', of the inner race, (n f_r / 2)(1 + (d / D) cos(phi));
            - 'FTF', cage frequency, (f_r / 2)(1 - (d / D) cos(phi));
            - 'BSF', ball spin frequency,
              (D f_r / (2 d))(1 - ((d / D) cos(phi))^2). A fault on a
              ball strikes both races, at twice this.
    """
    ratio = elementDiameter / pitchDiameter * np.cos(np.radians(contactAngle))
    return {'BPFO': 0.5 * numElements * shaftFrequency * (1 - ratio),
            'BPFI': 0.5 * numElements * shaftFrequency * (1 + ratio),
            'FTF': 0.5 * shaftFrequency * (1 - ratio),
            'BSF': pitchDiameter * shaftFrequency / (2 * elementDiameter)
            * (1 - ratio**2)}


def envelope_spectrum(signal, samplingRate, band):
    """
    Spectrum of the envelope of a signal in a frequency band.

    Parameters (default), (type):
    ------------------------------

        * signal (), (array-like):
            vibration, one channel;

        * samplingRate (), (int):
            sampling rate, in Hz;

        * band (), (tuple):
            lower and upper frequencies of the band that the impacts
            excite, in Hz, usually around a resonance of the housing;

    Return (type):
    --------------

        * frequency (ndarray):
            frequencies, in Hz;

        * amplitude (ndarray):
            spectrum of the envelope, without its mean. A fault shows
            as a line at its rate, with harmonics.
    """
    signal = np.asarray(signal, dtype=float)
    sos = ss.butter(4, band, btype='bandpass', fs=samplingRate, output='sos')
    envelope = np.abs(ss.hilbert(ss.sosfiltfilt(sos, signal)))
    envelope = envelope - np.mean(envelope)
    amplitude = 2 * np.abs(np.fft.rfft(envelope * np.hanning(envelope.size))) \
        / np.sum(np.hanning(envelope.size))
    return np.fft.rfftfreq(envelope.size, 1 / samplingRate), amplitude


class MachineryPanel(Demo):
    """
    A simulated machine. In the run-up, orders 1 and 2 of the shaft
    cross a resonance of the structure: slanted lines and a vertical
    one on the speed map, and two sharp lines in the order spectrum
    where the ordinary spectrum is a smear. In the bearing view, a
    fault of the outer race, too weak to see in the spectrum, is the
    highest line of the spectrum of the envelope.
    """

    title = 'Rotating machinery'
    figureSize = (10.5, 7)
    sliders = (('top', 'Top speed [rpm]', 1200., 6000., 3600., 100.),
               ('fault', 'Bearing fault (impact size)', 0., 2., 0.6, 0.05),
               ('noise', 'Noise', 0., 2., 0.5, 0.05))
    choices = (('view', 'View', ('speed map', 'order spectrum',
                                 'bearing envelope')),)
    samplingRate = 8192
    #: Geometry of the bearing of the panel: n, d and D.
    bearing = (9, 7.94, 39.04)

    def build(self, area):
        self.axes = self.figure.add_subplot(area)

    def run_up(self):
        """Vibration of the run-up of the panel and its speed, in Hz,
        at each sample."""
        fs = self.samplingRate
        time = np.arange(6 * fs) / fs
        speed = np.linspace(5., self.values['top'] / 60., time.size)
        turns = np.cumsum(speed) / fs
        rng = np.random.default_rng(0)
        force = np.sin(2 * np.pi * turns) + 0.5 * np.sin(4 * np.pi * turns)
        # A resonance of the structure at 60 Hz.
        b, a = ss.iirpeak(60., 8., fs=fs)
        return force + 4 * ss.lfilter(b, a, force) \
            + 0.2 * self.values['noise'] * rng.standard_normal(time.size), \
            speed

    def steady(self):
        """Vibration at the top speed with the bearing fault, and the
        rate of the fault, in Hz."""
        fs = self.samplingRate
        shaft = self.values['top'] / 60.
        rate = bearing_frequencies(shaft, *self.bearing)['BPFO']
        time = np.arange(4 * fs) / fs
        rng = np.random.default_rng(1)
        impacts = np.zeros(time.size)
        impacts[np.round(np.arange(0., time[-1], 1 / rate)
                         * fs).astype(int)] = 1.
        ring = np.exp(-np.arange(200) / 25.) \
            * np.sin(2 * np.pi * 2500. * np.arange(200) / fs)
        return np.sin(2 * np.pi * shaft * time) \
            + self.values['fault'] * ss.lfilter(ring, 1., impacts) \
            + 0.3 * self.values['noise'] * rng.standard_normal(time.size), \
            rate

    def draw(self):
        fs = self.samplingRate
        axes = self.axes
        axes.clear()
        view = self.values['view']
        if view == 'bearing envelope':
            signal, self.faultRate = self.steady()
            frequency, amplitude = envelope_spectrum(signal, fs,
                                                     (1800., 3200.))
            keep = frequency < 6 * self.faultRate
            self.result = (frequency[keep], amplitude[keep])
            axes.plot(frequency[keep], amplitude[keep], color='C0')
            for harmonic in (1, 2, 3):
                axes.axvline(harmonic * self.faultRate, color='C3',
                             linestyle='--', linewidth=0.8)
            axes.set_xlabel('Frequency [Hz]')
            axes.set_ylabel('Envelope spectrum')
            axes.set_title('Outer race fault frequency: %.1f Hz'
                           % self.faultRate, fontsize=9)
            return
        signal, speed = self.run_up()
        if view == 'speed map':
            frequency, blockSpeed, amplitude = speed_map(signal, fs, speed)
            keep = frequency <= 250.
            self.result = (frequency[keep], blockSpeed, amplitude[keep])
            with np.errstate(divide='ignore'):
                level = 20 * np.log10(amplitude[keep])
            axes.pcolormesh(60 * blockSpeed, frequency[keep], level,
                            shading='auto', cmap='magma',
                            vmin=np.max(level) - 50)
            axes.set_xlabel('Speed [rpm]')
            axes.set_ylabel('Frequency [Hz]')
        else:
            order, amplitude = order_spectrum(order_track(signal, fs, speed))
            keep = order <= 6
            self.result = (order[keep], amplitude[keep])
            axes.plot(order[keep], amplitude[keep], color='C0')
            axes.set_xlabel('Order')
            axes.set_ylabel('Amplitude')
