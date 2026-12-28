# -*- coding: utf-8 -*-
"""
Locating a sound source with more than one microphone.

A wave reaches the microphones of an array at different times, and the
differences tell where it comes from:

    * between two microphones, the delay is found by the generalized
      cross-correlation with the phase transform (GCC-PHAT), which
      keeps only the phase of the cross spectrum and gives a sharp peak
      even with a reverberant or a coloured signal. A delay tau between
      microphones a distance d apart is a direction
      theta = arcsin(c tau / d) from the broadside of the pair;
    * with an array, delay-and-sum beamforming aims at each direction
      in turn: the signals are delayed so that a wave from that
      direction lines up, and summed. The power of the sum along the
      directions is a map with a peak at each source.

An array cannot tell apart directions whose delays differ by a whole
period between neighbouring microphones. Above the frequency c / (2 d)
of a line array with spacing d, false peaks appear: spatial aliasing.
Its resolution, the width of its beam, is about the wavelength over its
length.

Everything here is for sources far from the array, whose waves arrive
as plane waves, and for free field.

Available functions and window:

    >>> pytta.localization.gcc_phat(x, y, samplingRate)
    >>> pytta.localization.direction_of_pair(delay, spacing)
    >>> pytta.localization.plane_wave(signal, positions, angle,
    ...                               samplingRate)
    >>> pytta.localization.delay_and_sum(signals, positions, samplingRate)
    >>> pytta.localization.ArrayPanel()
"""

import numpy as np

from .edu._demo import Demo


__all__ = ['gcc_phat', 'direction_of_pair', 'plane_wave', 'delay_and_sum',
           'ArrayPanel']


def gcc_phat(x, y, samplingRate, maxDelay=None, interpolation=16):
    """
    Delay between two signals by the generalized cross-correlation with
    the phase transform.

    Parameters (default), (type):
    ------------------------------

        * x, y (), (array-like):
            the two signals, of the same length;

        * samplingRate (), (int):
            sampling rate, in Hz;

        * maxDelay (None), (float):
            largest delay searched, in seconds, e.g. the distance of
            the microphones over the speed of sound. None searches half
            the length of the signals;

        * interpolation (16), (int):
            the correlation is computed on a grid this many times finer
            than the samples;

    Return (type):
    --------------

        * delay (float):
            delay of `y` with respect to `x`, in seconds, positive when
            `y` is late;

        * lags (ndarray), correlation (ndarray):
            the correlation function along the delay, in seconds, to
            plot.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if x.size != y.size:
        raise ValueError("The two signals must have the same length.")
    size = 2 * x.size
    cross = np.fft.rfft(y, size) * np.conj(np.fft.rfft(x, size))
    cross /= np.maximum(np.abs(cross), 1e-12 * np.max(np.abs(cross)))
    fine = interpolation * size
    correlation = np.fft.irfft(cross, fine)
    limit = fine // 2 if maxDelay is None \
        else min(int(np.ceil(maxDelay * samplingRate * interpolation)),
                 fine // 2)
    correlation = np.concatenate([correlation[-limit:],
                                  correlation[:limit + 1]])
    lags = np.arange(-limit, limit + 1) / (samplingRate * interpolation)
    return float(lags[np.argmax(correlation)]), lags, correlation


def direction_of_pair(delay, spacing, speedOfSound=343.):
    """
    Direction of a far source from the delay between two microphones,
    in degrees from the broadside of the pair: arcsin(c tau / d),
    positive towards the microphone that hears it first. A pair cannot
    tell the front from the back. A delay larger than d / c is cut at
    90 degrees.
    """
    return float(np.degrees(np.arcsin(np.clip(
        speedOfSound * delay / spacing, -1., 1.))))


def _delays(positions, angle, speedOfSound):
    # Arrival time of a plane wave from `angle` at each microphone,
    # relative to the origin. The angle is from the y axis (broadside
    # of an array along x), positive towards +x.
    positions = np.atleast_2d(np.asarray(positions, dtype=float))
    direction = np.array([np.sin(np.radians(angle)),
                          np.cos(np.radians(angle))])
    return -positions[:, :2] @ direction / speedOfSound


def plane_wave(signal, positions, angle, samplingRate, speedOfSound=343.):
    """
    What the microphones of an array record from a far source: the
    signal with the delay of each microphone, exact to a fraction of a
    sample.

    Parameters (default), (type):
    ------------------------------

        * signal (), (array-like):
            signal of the source;

        * positions (), (array-like):
            positions of the microphones, (microphones, 2), in metres.
            A line array lies along x;

        * angle (), (float):
            direction of the source, in degrees from the y axis,
            positive towards +x;

        * samplingRate (), (int):
            sampling rate, in Hz;

        * speedOfSound (343.), (float):
            in m/s;

    Return (type):
    --------------

        * signals (ndarray):
            (samples, microphones). The signal is taken as periodic, so
            it should start and end in silence, or be noise.
    """
    signal = np.asarray(signal, dtype=float)
    spectrum = np.fft.rfft(signal)
    frequency = np.fft.rfftfreq(signal.size, 1 / samplingRate)
    delays = _delays(positions, angle, speedOfSound)
    shifted = spectrum[:, None] * np.exp(-2j * np.pi * frequency[:, None]
                                         * delays[None, :])
    return np.fft.irfft(shifted, signal.size, axis=0)


def delay_and_sum(signals, positions, samplingRate, angles=None,
                  band=(200., 4000.), speedOfSound=343.):
    """
    Map of the power that arrives from each direction, by delay-and-sum
    beamforming in the frequency domain.

    Parameters (default), (type):
    ------------------------------

        * signals (), (array-like):
            recordings, (samples, microphones);

        * positions (), (array-like):
            positions of the microphones, (microphones, 2), in metres;

        * samplingRate (), (int):
            sampling rate, in Hz;

        * angles (None), (array-like):
            directions of the map, in degrees. None takes -90 to 90 in
            steps of half a degree;

        * band (200., 4000.), (tuple):
            frequency range used, in Hz. Its upper end should stay
            below c / (2 d) for a map without false peaks;

        * speedOfSound (343.), (float):
            in m/s;

    Return (type):
    --------------

        * angles (ndarray):
            directions, in degrees;

        * level (ndarray):
            power of the beam aimed at each direction, in dB relative
            to its highest value;

        * estimate (float):
            direction of the highest value, in degrees.
    """
    signals = np.asarray(signals, dtype=float)
    if angles is None:
        angles = np.arange(-90., 90.25, 0.5)
    angles = np.asarray(angles, dtype=float)
    spectra = np.fft.rfft(signals, axis=0)
    frequency = np.fft.rfftfreq(signals.shape[0], 1 / samplingRate)
    inside = (frequency >= band[0]) & (frequency <= band[1])
    spectra, frequency = spectra[inside], frequency[inside]
    power = np.empty(angles.size)
    for index, angle in enumerate(angles):
        delays = _delays(positions, angle, speedOfSound)
        steering = np.exp(2j * np.pi * frequency[:, None] * delays[None, :])
        power[index] = np.sum(np.abs(np.sum(spectra * steering, axis=1))**2)
    with np.errstate(divide='ignore'):
        level = 10 * np.log10(power / np.max(power))
    return angles, level, float(angles[np.argmax(power)])


class ArrayPanel(Demo):
    """
    A line of microphones and one or two far sources of noise: the map
    of delay-and-sum beamforming along the direction, with the true
    directions marked. More microphones narrow the beam; a spacing
    larger than half a wavelength of the highest frequency brings false
    peaks.
    """

    title = 'Source localization with a microphone array'
    figureSize = (10.5, 7)
    sliders = (('angle', 'Direction of the source [deg]', -80., 80., 25.,
                1.),
               ('microphones', 'Microphones', 2., 16., 8., 1.),
               ('spacing', 'Spacing [cm]', 2., 40., 6., 1.),
               ('highest', 'Highest frequency [Hz]', 500., 4000., 2500.,
                100.))
    choices = (('sources', 'Sources', ('one', 'two')),)
    samplingRate = 16000

    def build(self, area):
        grid = area.subgridspec(2, 1, hspace=0.38, height_ratios=(2, 1))
        self.mapAxes = self.figure.add_subplot(grid[0])
        self.arrayAxes = self.figure.add_subplot(grid[1])

    def draw(self):
        fs = self.samplingRate
        count = int(self.values['microphones'])
        spacing = self.values['spacing'] / 100.
        positions = np.column_stack(
            [(np.arange(count) - (count - 1) / 2) * spacing,
             np.zeros(count)])
        rng = np.random.default_rng(0)
        directions = [self.values['angle']]
        if self.values['sources'] == 'two':
            directions.append(-self.values['angle'] - 10.)
        signals = sum(plane_wave(rng.standard_normal(4096), positions,
                                 direction, fs)
                      for direction in directions)
        signals = signals + 0.1 * rng.standard_normal(signals.shape)
        angles, level, self.estimate = delay_and_sum(
            signals, positions, fs, band=(200., self.values['highest']))
        self.level = level
        #: Frequency above which this array shows false peaks, in Hz.
        self.aliasing = 343. / (2 * spacing)
        axes = self.mapAxes
        axes.clear()
        axes.plot(angles, level, color='C0')
        for direction in directions:
            axes.axvline(direction, color='C3', linestyle='--',
                         linewidth=0.9)
        axes.set_xlim(-90, 90)
        axes.set_ylim(-30, 1)
        axes.set_xlabel('Direction [deg]')
        axes.set_ylabel('Beam power [dB]')
        axes.set_title('Estimate %.1f deg; false peaks above %.0f Hz'
                       % (self.estimate, self.aliasing), fontsize=9)
        axes = self.arrayAxes
        axes.clear()
        axes.plot(positions[:, 0], positions[:, 1], 'ko')
        for direction in directions:
            axes.plot([0, 0.5 * np.sin(np.radians(direction))],
                      [0, 0.5 * np.cos(np.radians(direction))], 'C3--')
        axes.set_xlim(-0.6, 0.6)
        axes.set_ylim(-0.05, 0.55)
        axes.set_aspect('equal')
        axes.set_xlabel('x [m]')
        axes.set_ylabel('y [m]')
