# -*- coding: utf-8 -*-
"""
Wave phenomena to see and to hear: standing waves, beats, interference,
the Doppler effect and the modes of a room.

    * a tube has standing waves at f = n c / (2 L) when its two ends are
      alike, both closed or both open, and at f = (2 n - 1) c / (4 L) when
      one is closed and the other open. The sound pressure is highest at a
      closed end and zero at an open one;
    * two tones close in frequency beat |f1 - f2| times a second;
    * two sources that radiate the same tone add where their distances
      differ by a whole number of wavelengths and cancel where they
      differ by half a wavelength more;
    * a source moving at the speed v is heard at f c / (c - v) ahead of
      it and at f c / (c + v) behind;
    * a rectangular room has modes at
      f = c / 2 ((nx / Lx)^2 + (ny / Ly)^2 + (nz / Lz)^2)^(1/2).

Available functions and windows:

    >>> pytta.edu.waves.tube_modes(length, ends)
    >>> pytta.edu.waves.tube_mode_shape(x, length, mode, ends)
    >>> pytta.edu.waves.beat_frequency(f1, f2)
    >>> pytta.edu.waves.two_source_field(x, y, spacing, frequency)
    >>> pytta.edu.waves.doppler_frequency(frequency, sourceSpeed)
    >>> pytta.edu.waves.doppler_passby(frequency, speed, distance)
    >>> pytta.edu.waves.room_mode_frequency(indices, dimensions)
    >>> pytta.edu.waves.StandingWaveDemo()
    >>> pytta.edu.waves.BeatsDemo()
    >>> pytta.edu.waves.InterferenceDemo()
    >>> pytta.edu.waves.DopplerDemo()
    >>> pytta.edu.waves.RoomModeDemo()
"""

import numpy as np

from ._demo import Demo


__all__ = ['tube_modes', 'tube_mode_shape', 'beat_frequency',
           'two_source_field', 'doppler_frequency', 'doppler_passby',
           'room_mode_frequency', 'StandingWaveDemo', 'BeatsDemo',
           'InterferenceDemo', 'DopplerDemo', 'RoomModeDemo']

ENDS = ('closed-closed', 'open-open', 'closed-open')


def tube_modes(length, ends='closed-closed', numModes=5, speedOfSound=343.):
    """
    Resonance frequencies of the air in a tube, in Hz.

    Parameters (default), (type):
    ------------------------------

        * length (), (float):
            length of the tube, in metres;

        * ends ('closed-closed'), (str):
            'closed-closed', 'open-open' or 'closed-open'. The end
            correction of an open end is not included;

        * numModes (5), (int):
            number of modes;

        * speedOfSound (343.), (float):
            speed of sound, in m/s;

    Return (type):
    --------------

        * frequencies (ndarray):
            n c / (2 L) for like ends, and (2 n - 1) c / (4 L) for a
            closed and an open end, with n from 1.
    """
    n = np.arange(1, int(numModes) + 1)
    if ends in ('closed-closed', 'open-open'):
        return n * speedOfSound / (2 * length)
    if ends == 'closed-open':
        return (2 * n - 1) * speedOfSound / (4 * length)
    raise ValueError("'ends' is one of %s." % (ENDS,))


def tube_mode_shape(x, length, mode=1, ends='closed-closed'):
    """
    Sound pressure of a mode along a tube, with a peak value of 1.

    cos(n pi x / L) with both ends closed, sin(n pi x / L) with both
    open, and cos((2 n - 1) pi x / (2 L)) with the end at x = 0 closed
    and the other open: the pressure has its highest value at a closed
    end, where the air cannot move, and is zero at an open one.
    """
    x = np.asarray(x, dtype=float)
    if ends == 'closed-closed':
        return np.cos(mode * np.pi * x / length)
    if ends == 'open-open':
        return np.sin(mode * np.pi * x / length)
    if ends == 'closed-open':
        return np.cos((2 * mode - 1) * np.pi * x / (2 * length))
    raise ValueError("'ends' is one of %s." % (ENDS,))


def beat_frequency(f1, f2):
    """Number of beats per second of two tones, |f1 - f2|, in Hz."""
    return abs(float(f1) - float(f2))


def two_source_field(x, y, spacing, frequency, phase=0., speedOfSound=343.):
    """
    Complex sound pressure of two point sources that radiate the same
    tone, at the points (x, y) of their plane.

    The sources are on the y axis, `spacing` apart and centred at the
    origin, each with the pressure exp(-j k r) / r at the distance r.

    Parameters (default), (type):
    ------------------------------

        * x, y (), (array-like):
            coordinates of the points, in metres;

        * spacing (), (float):
            distance between the sources, in metres;

        * frequency (), (float):
            frequency of the tone, in Hz;

        * phase (0.), (float):
            phase of the second source relative to the first, in
            radians. With pi the two form a dipole;

        * speedOfSound (343.), (float):
            speed of sound, in m/s;

    Return (type):
    --------------

        * pressure (ndarray):
            complex pressure at each point.
    """
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    k = 2 * np.pi * frequency / speedOfSound
    r1 = np.hypot(x, y - spacing / 2)
    r2 = np.hypot(x, y + spacing / 2)
    with np.errstate(divide='ignore', invalid='ignore'):
        return np.exp(-1j * k * r1) / r1 \
            + np.exp(1j * phase) * np.exp(-1j * k * r2) / r2


def doppler_frequency(frequency, sourceSpeed, observerSpeed=0.,
                      speedOfSound=343.):
    """
    Frequency heard from a moving source, in Hz:
    f (c + v_observer) / (c - v_source), with each speed positive when
    it brings the two closer and negative when they move apart.
    """
    if abs(sourceSpeed) >= speedOfSound:
        raise ValueError("The source must be slower than sound.")
    return frequency * (speedOfSound + observerSpeed) \
        / (speedOfSound - sourceSpeed)


def doppler_passby(frequency, speed, distance=10., duration=6.,
                   samplingRate=44100, speedOfSound=343.):
    """
    Sound of a source that passes by an observer on a straight line.

    Parameters (default), (type):
    ------------------------------

        * frequency (), (float):
            frequency of the tone of the source, in Hz;

        * speed (), (float):
            speed of the source, in m/s;

        * distance (10.), (float):
            shortest distance between the path and the observer, in
            metres;

        * duration (6.), (float):
            duration, in seconds, with the source at its closest in the
            middle;

        * samplingRate (44100), (int):
            sampling rate, in Hz;

        * speedOfSound (343.), (float):
            speed of sound, in m/s;

    Return (type):
    --------------

        * signal (ndarray):
            sound pressure at the observer, with the level falling with
            the distance. The sound heard at the time t left the source
            at the earlier time when it was at the distance c (t - te);

        * heard (ndarray):
            frequency heard at each instant, in Hz.
    """
    time = np.arange(int(duration * samplingRate)) / samplingRate \
        - duration / 2
    # Emission time te of what arrives at t: c (t - te) = r(te), with
    # r(te)^2 = distance^2 + (speed te)^2, a quadratic equation in te.
    c, v = speedOfSound, speed
    a, b = c**2 - v**2, -2 * c**2 * time
    emitted = (-b - np.sqrt(b**2 - 4 * a * (c**2 * time**2 - distance**2))) \
        / (2 * a)
    radius = c * (time - emitted)
    heard = frequency * np.gradient(emitted, time)
    return np.sin(2 * np.pi * frequency * emitted) * distance / radius, heard


def room_mode_frequency(indices, dimensions, speedOfSound=343.):
    """
    Frequency of a mode of a rectangular room with rigid walls, in Hz:
    c / 2 (sum((n_i / L_i)^2))^(1/2).

    Parameters (default), (type):
    ------------------------------

        * indices (), (array-like):
            mode numbers (nx, ny, nz), or (nx, ny) for a mode with no
            variation in height;

        * dimensions (), (array-like):
            dimensions of the room for the same axes, in metres;

        * speedOfSound (343.), (float):
            speed of sound, in m/s.
    """
    indices = np.asarray(indices, dtype=float)
    dimensions = np.asarray(dimensions, dtype=float)
    if indices.shape != dimensions.shape:
        raise ValueError("One dimension is needed for each mode number.")
    return float(speedOfSound / 2 * np.sqrt(np.sum((indices
                                                    / dimensions)**2)))


class StandingWaveDemo(Demo):
    """
    The sound pressure along a tube for one of its modes, at an instant
    of its period: where it swings most and where it never does.
    """

    title = 'Standing wave in a tube'
    sliders = (('mode', 'Mode n', 1., 6., 1., 1.),
               ('length', 'Length [m]', 0.2, 3., 1., 0.05),
               ('phase', 'Instant [periods]', 0., 1., 0., 0.02))
    choices = (('ends', 'Ends', ENDS),)

    def build(self, area):
        self.axes = self.figure.add_subplot(area)
        self.axes.set_xlabel('Position [m]')
        self.axes.set_ylabel('Sound pressure')
        self._wave, = self.axes.plot([], [], color='tab:blue')
        self._upper, = self.axes.plot([], [], color='0.7', linestyle='--')
        self._lower, = self.axes.plot([], [], color='0.7', linestyle='--')
        self.axes.set_ylim(-1.2, 1.2)

    @property
    def frequency(self):
        """Frequency of the mode shown, in Hz."""
        return float(tube_modes(self.values['length'], self.values['ends'],
                                int(self.values['mode']))[-1])

    def draw(self):
        length, mode = self.values['length'], int(self.values['mode'])
        x = np.linspace(0, length, 400)
        shape = tube_mode_shape(x, length, mode, self.values['ends'])
        self._wave.set_data(x, shape * np.cos(2 * np.pi
                                              * self.values['phase']))
        self._upper.set_data(x, np.abs(shape))
        self._lower.set_data(x, -np.abs(shape))
        self.axes.set_xlim(0, length)
        self.axes.set_title('%s, mode %d: %.1f Hz' % (self.values['ends'],
                                                       mode, self.frequency),
                            fontsize=9)

    def sound(self):
        time = np.arange(44100) / 44100
        return 0.5 * np.sin(2 * np.pi * self.frequency * time), 44100


class BeatsDemo(Demo):
    """Two tones close in frequency, their sum and its slow envelope."""

    title = 'Beats'
    sliders = (('f1', 'First tone [Hz]', 200., 500., 440., 1.),
               ('f2', 'Second tone [Hz]', 200., 500., 444., 1.))

    def build(self, area):
        self.axes = self.figure.add_subplot(area)
        self.axes.set_xlabel('Time [s]')
        self._time = np.linspace(0, 1, 8000)
        self._sum, = self.axes.plot(self._time, 0 * self._time,
                                    color='tab:blue', linewidth=0.6)
        self._envelope, = self.axes.plot(self._time, 0 * self._time,
                                         color='tab:red')
        self.axes.set_ylim(-2.2, 2.2)

    @property
    def beats(self):
        """Beats per second."""
        return beat_frequency(self.values['f1'], self.values['f2'])

    def draw(self):
        f1, f2, t = self.values['f1'], self.values['f2'], self._time
        self._sum.set_ydata(np.sin(2 * np.pi * f1 * t)
                            + np.sin(2 * np.pi * f2 * t))
        self._envelope.set_ydata(2 * np.abs(np.cos(np.pi * (f1 - f2) * t)))
        self.axes.set_title('%g beats per second' % self.beats, fontsize=9)

    def sound(self):
        time = np.arange(3 * 44100) / 44100
        return 0.4 * (np.sin(2 * np.pi * self.values['f1'] * time)
                      + np.sin(2 * np.pi * self.values['f2'] * time)), 44100


class InterferenceDemo(Demo):
    """
    Map of the sound level around two sources of the same tone, with the
    directions in which they add and cancel.
    """

    title = 'Interference of two sources'
    sliders = (('frequency', 'Frequency [Hz]', 100., 2000., 500., 10.),
               ('spacing', 'Spacing [m]', 0.05, 2., 0.7, 0.05))
    choices = (('phase', 'Second source', ('in phase', 'inverted')),)

    def build(self, area):
        self.axes = self.figure.add_subplot(area)
        self.axes.set_xlabel('x [m]')
        self.axes.set_ylabel('y [m]')
        self.axes.set_aspect('equal')
        axis = np.linspace(-4, 4, 161)
        self._x, self._y = np.meshgrid(axis + 4.02, axis)
        self._mesh = self.axes.pcolormesh(self._x, self._y, 0 * self._x,
                                          shading='auto', vmin=-40, vmax=0)
        self._sources, = self.axes.plot([], [], 'o', color='tab:red')
        self.figure.colorbar(self._mesh, ax=self.axes, label='Level [dB]')

    def level(self):
        """Level of the map, in dB re its highest value."""
        phase = np.pi if self.values['phase'] == 'inverted' else 0.
        pressure = two_source_field(self._x, self._y, self.values['spacing'],
                                    self.values['frequency'], phase)
        with np.errstate(divide='ignore'):
            level = 20 * np.log10(np.abs(pressure))
        return level - np.max(level[np.isfinite(level)])

    @property
    def firstNull(self):
        """Angle from the x axis of the first direction of cancellation,
        in degrees, or nan when the spacing is below half a wavelength
        (a quarter for inverted sources there is always one at 0)."""
        wavelength = 343. / self.values['frequency']
        if self.values['phase'] == 'inverted':
            return 0.
        ratio = wavelength / (2 * self.values['spacing'])
        return float(np.degrees(np.arcsin(ratio))) if ratio <= 1 else np.nan

    def draw(self):
        self._mesh.set_array(self.level().ravel())
        half = self.values['spacing'] / 2
        self._sources.set_data([0, 0], [half, -half])
        null = self.firstNull
        self.axes.set_title(
            'wavelength %.2f m, first cancellation at %s'
            % (343. / self.values['frequency'],
               'no angle' if np.isnan(null) else '%.0f degrees' % null),
            fontsize=9)


class DopplerDemo(Demo):
    """
    Wavefronts of a moving source, crowded ahead of it and spread out
    behind, with the frequencies heard on each side and the sound of the
    source passing by.
    """

    title = 'Doppler effect'
    sliders = (('speed', 'Speed [m/s]', 0., 300., 60., 5.),
               ('frequency', 'Frequency [Hz]', 100., 1000., 400., 10.))

    def build(self, area):
        self.axes = self.figure.add_subplot(area)
        self.axes.set_aspect('equal')
        self.axes.set_xlabel('x [m]')
        self.axes.set_xlim(-12, 12)
        self.axes.set_ylim(-7, 7)

    @property
    def ahead(self):
        """Frequency heard ahead of the source, in Hz."""
        return doppler_frequency(self.values['frequency'],
                                 self.values['speed'])

    @property
    def behind(self):
        """Frequency heard behind the source, in Hz."""
        return doppler_frequency(self.values['frequency'],
                                 -self.values['speed'])

    def draw(self):
        for artist in list(self.axes.patches) + list(self.axes.lines):
            artist.remove()
        import matplotlib.patches as patches
        speed = self.values['speed']
        # A wavefront every 5 ms, drawn at the instant the source is at
        # the origin: each one is centred where the source was.
        for age in 0.005 * np.arange(1, 9):
            self.axes.add_patch(patches.Circle(
                (-speed * age, 0), 343. * age, fill=False, color='tab:blue',
                linewidth=0.8))
        self.axes.plot([0], [0], 'o', color='tab:red')
        self.axes.set_title('ahead %.0f Hz, behind %.0f Hz'
                            % (self.ahead, self.behind), fontsize=9)

    def sound(self):
        return 0.6 * doppler_passby(self.values['frequency'],
                                    self.values['speed'])[0], 44100


class RoomModeDemo(Demo):
    """
    Sound pressure of a mode of a rectangular room, seen from above:
    where a listener or a microphone would find the mode and where not.
    """

    title = 'Modes of a rectangular room'
    sliders = (('nx', 'Mode number along x', 0., 5., 1., 1.),
               ('ny', 'Mode number along y', 0., 5., 0., 1.),
               ('lx', 'Length x [m]', 2., 10., 5., 0.1),
               ('ly', 'Length y [m]', 2., 10., 4., 0.1))

    def build(self, area):
        self.axes = self.figure.add_subplot(area)
        self.axes.set_aspect('equal')
        self.axes.set_xlabel('x [m]')
        self.axes.set_ylabel('y [m]')

    @property
    def frequency(self):
        """Frequency of the mode shown, in Hz."""
        return room_mode_frequency(
            (self.values['nx'], self.values['ny']),
            (self.values['lx'], self.values['ly']))

    def draw(self):
        self.axes.clear()
        lx, ly = self.values['lx'], self.values['ly']
        x, y = np.meshgrid(np.linspace(0, lx, 80), np.linspace(0, ly, 80))
        shape = np.cos(self.values['nx'] * np.pi * x / lx) \
            * np.cos(self.values['ny'] * np.pi * y / ly)
        self.axes.pcolormesh(x, y, shape, shading='auto', cmap='RdBu',
                             vmin=-1, vmax=1)
        self.axes.set_aspect('equal')
        self.axes.set_xlabel('x [m]')
        self.axes.set_ylabel('y [m]')
        self.axes.set_title('mode (%d, %d, 0): %.1f Hz'
                            % (self.values['nx'], self.values['ny'],
                               self.frequency), fontsize=9)
