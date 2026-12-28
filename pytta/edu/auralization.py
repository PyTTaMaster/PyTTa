# -*- coding: utf-8 -*-
"""
Auralization for the classroom: hear a sound in a room that does not
exist, or in one that was measured.

A room acts on a sound as a filter, its impulse response. Convolving a
recording made without reflections with that response gives what a
listener in the room would hear. The response can be measured, with the
rest of PyTTa, or computed. Here it is computed for a rectangular room by
the image source method of Allen and Berkley (1979): each reflection is
the direct sound of an image of the source in a mirrored copy of the room,
weakened by the walls that it crossed and by the distance.

The model is the simplest one that can be heard, and it is meant to show
how the size and the absorption of a room change its sound:

    * the walls reflect as mirrors, with one reflection factor for all
      frequencies, (1 - alpha)^(1/2). There is no scattering, so the
      decay of a room with even absorption comes out longer than the
      Eyring formula gives, and a room with parallel hard walls flutters;
    * each reflection is put at the nearest sample, which is enough to
      listen to and too coarse for studies of phase;
    * the source and the receiver have no directivity, and there is one
      channel.

Reference:

    * J. B. Allen, D. A. Berkley, "Image method for efficiently simulating
      small-room acoustics", J. Acoust. Soc. Am. 65 (4), 943-950, 1979.

Available functions and windows:

    >>> pytta.edu.auralization.image_source_ir(dimensions, source,
    ...                                        receiver, alpha)
    >>> pytta.edu.auralization.decay_time(ir, samplingRate)
    >>> pytta.edu.auralization.dry_signal(samplingRate)
    >>> pytta.edu.auralization.auralize(dry, ir)
    >>> pytta.edu.auralization.AuralizationDemo()
"""

import numpy as np
import scipy.signal as ss

from ._demo import Demo


__all__ = ['image_source_ir', 'decay_time', 'dry_signal', 'auralize',
           'AuralizationDemo']


def image_source_ir(dimensions, source, receiver, alpha=0.2,
                    samplingRate=44100, duration=0.5, speedOfSound=343.):
    """
    Impulse response of a rectangular room by the image source method.

    Parameters (default), (type):
    ------------------------------

        * dimensions (), (tuple):
            length, width and height of the room (Lx, Ly, Lz), in
            metres;

        * source, receiver (), (tuple):
            positions (x, y, z) inside the room, in metres, with the
            origin at a corner;

        * alpha (0.2), (float | sequence of 6):
            absorption coefficient of the surfaces, one for all or one
            for each in the order: x = 0, x = Lx, y = 0, y = Ly, the
            floor and the ceiling;

        * samplingRate (44100), (int):
            sampling rate, in Hz;

        * duration (0.5), (float):
            length of the response, in seconds. The number of images
            grows with its cube;

        * speedOfSound (343.), (float):
            speed of sound, in m/s;

    Return (type):
    --------------

        * ir (ndarray):
            the response, with the sound pressure of a source of unit
            strength: the direct sound has the amplitude 1 / (4 pi d).
    """
    L = np.asarray(dimensions, dtype=float)
    s = np.asarray(source, dtype=float)
    r = np.asarray(receiver, dtype=float)
    if L.shape != (3,) or s.shape != (3,) or r.shape != (3,):
        raise ValueError("The room and the positions have three "
                         "coordinates.")
    if np.any(s <= 0) or np.any(s >= L) or np.any(r <= 0) or np.any(r >= L):
        raise ValueError("The source and the receiver must be inside the "
                         "room.")
    alpha = np.broadcast_to(np.asarray(alpha, dtype=float), (6,))
    if np.any(alpha < 0) or np.any(alpha > 1):
        raise ValueError("An absorption coefficient is from 0 to 1.")
    beta = np.sqrt(1 - alpha).reshape(3, 2)
    numSamples = int(round(duration * samplingRate))
    reach = speedOfSound * duration
    ir = np.zeros(numSamples)
    # Along each axis the images are at 2 n L + s and 2 n L - s, and the
    # sound of the image crosses the wall at 0 |n - q| times and the wall
    # at L |n| times, with q = 1 for the mirrored one.
    distance, gain = [], []
    for axis in range(3):
        most = int(np.ceil(reach / (2 * L[axis]))) + 1
        n = np.arange(-most, most + 1)
        position = np.r_[2 * n * L[axis] + s[axis],
                         2 * n * L[axis] - s[axis]]
        q = np.r_[np.zeros(n.size), np.ones(n.size)]
        both = np.r_[n, n]
        distance.append(position - r[axis])
        gain.append(beta[axis, 0]**np.abs(both - q)
                    * beta[axis, 1]**np.abs(both))
    dx, dy, dz = np.meshgrid(*distance, indexing='ij', sparse=True)
    gx, gy, gz = np.meshgrid(*gain, indexing='ij', sparse=True)
    d = np.sqrt(dx**2 + dy**2 + dz**2)
    amplitude = gx * gy * gz / (4 * np.pi * d)
    index = np.round(d / speedOfSound * samplingRate).astype(int)
    inside = index < numSamples
    np.add.at(ir, index[inside], amplitude[inside])
    return ir


def decay_time(ir, samplingRate, start=-5., end=-25.):
    """
    Reverberation time of an impulse response, in seconds, from the
    slope of its backward integrated energy between `start` and `end`
    dB, taken to 60 dB. The defaults give T20.
    """
    energy = np.asarray(ir, dtype=float)**2
    curve = np.cumsum(energy[::-1])[::-1]
    with np.errstate(divide='ignore'):
        level = 10 * np.log10(curve / curve[0])
    time = np.arange(level.size) / samplingRate
    inside = (level <= start) & (level >= end)
    if np.count_nonzero(inside) < 2:
        return np.nan
    return float(-60 / np.polyfit(time[inside], level[inside], 1)[0])


def dry_signal(samplingRate=44100, seed=0):
    """
    A sound with no room in it, to auralize when no anechoic recording
    is at hand: three hand claps and a short phrase of five vowel-like
    tones, about three seconds long.

    Parameters (default), (type):
    ------------------------------

        * samplingRate (44100), (int):
            sampling rate, in Hz;

        * seed (0), (int):
            seed of the noise of the claps;

    Return (type):
    --------------

        * signal (ndarray):
            the sound, one channel, with a peak of 0.5.
    """
    fs = int(samplingRate)
    rng = np.random.default_rng(seed)
    out = np.zeros(int(3.2 * fs))
    for start in (0.1, 0.45, 0.8):
        n = int(0.02 * fs)
        burst = rng.standard_normal(n) * np.exp(-np.arange(n) / (0.003 * fs))
        i = int(start * fs)
        out[i:i + n] += burst
    # Vowels: a pulse train through two resonances.
    notes = ((1.3, 140., (700., 1100.)), (1.65, 157., (300., 2300.)),
             (2.0, 175., (500., 900.)), (2.35, 157., (400., 2000.)),
             (2.7, 140., (700., 1100.)))
    for start, pitch, formants in notes:
        n = int(0.28 * fs)
        pulses = np.zeros(n)
        pulses[np.arange(0, n - 1, fs / pitch).astype(int)] = 1.
        vowel = pulses
        for frequency in formants:
            radius = np.exp(-np.pi * 90. / fs)
            angle = 2 * np.pi * frequency / fs
            vowel = ss.lfilter([1.], [1, -2 * radius * np.cos(angle),
                                      radius**2], vowel)
        vowel *= np.hanning(n)
        i = int(start * fs)
        out[i:i + n] += vowel / np.max(np.abs(vowel))
    return 0.5 * out / np.max(np.abs(out))


def auralize(dry, ir, normalize=True):
    """
    Convolve a dry sound with an impulse response.

    Parameters (default), (type):
    ------------------------------

        * dry (), (SignalObj | ndarray):
            sound with no room in it, one channel;

        * ir (), (SignalObj | ImpulsiveResponse | ndarray):
            impulse response at the same sampling rate, one channel;

        * normalize (True), (bool):
            scale the result to a peak of 0.5, so that it can be played
            without clipping. False keeps the level that the response
            gives;

    Return (type):
    --------------

        * wet (ndarray):
            the sound in the room, as long as the two together.
    """
    def samples(signal):
        if hasattr(signal, 'systemSignal'):
            signal = signal.systemSignal
        if hasattr(signal, 'timeSignal'):
            signal = signal.timeSignal
        return np.squeeze(np.asarray(signal, dtype=float))

    wet = ss.fftconvolve(samples(dry), samples(ir))
    if normalize and np.any(wet):
        wet = 0.5 * wet / np.max(np.abs(wet))
    return wet


class AuralizationDemo(Demo):
    """
    A rectangular room on sliders, its impulse response and its decay,
    and the dry sound or the sound in the room to listen to.

    Change the absorption and listen again: the picture shows the
    reverberation time, and the ear what it means.
    """

    title = 'Auralization of a rectangular room'
    samplingRate = 22050
    sliders = (('length', 'Length [m]', 3., 20., 8., 0.5),
               ('width', 'Width [m]', 3., 15., 6., 0.5),
               ('height', 'Height [m]', 2.2, 8., 3., 0.1),
               ('alpha', 'Absorption coefficient', 0.05, 0.9, 0.2, 0.05),
               ('distance', 'Source to listener [m]', 0.5, 2.5, 2., 0.1))
    choices = (('listen', 'Listen to', ('room', 'dry')),)

    def build(self, area):
        grid = area.subgridspec(2, 1, hspace=0.4)
        self.responseAxes = self.figure.add_subplot(grid[0])
        self.decayAxes = self.figure.add_subplot(grid[1])
        self.responseAxes.set_ylabel('Response [dB]')
        self.decayAxes.set_ylabel('Decay [dB]')
        self.decayAxes.set_xlabel('Time [s]')
        self._response, = self.responseAxes.plot([], [], color='tab:blue',
                                                 linewidth=0.5)
        self._decay, = self.decayAxes.plot([], [], color='tab:red')
        self.responseAxes.set_ylim(-70, 3)
        self.decayAxes.set_ylim(-60, 3)
        self._cache = (None, None)

    def response(self):
        """Impulse response of the room of the window."""
        key = tuple(self.values[name] for name in
                    ('length', 'width', 'height', 'alpha', 'distance'))
        if self._cache[0] != key:
            L = (self.values['length'], self.values['width'],
                 self.values['height'])
            source = (0.3 * L[0], 0.4 * L[1], 1.5)
            receiver = (source[0] + self.values['distance'], source[1] + 0.2,
                        1.2)
            ir = image_source_ir(L, source, receiver, self.values['alpha'],
                                 self.samplingRate, duration=0.6)
            self._cache = (key, ir)
        return self._cache[1]

    @property
    def reverberationTime(self):
        """T20 of the response, in seconds."""
        return decay_time(self.response(), self.samplingRate)

    def draw(self):
        ir = self.response()
        time = np.arange(ir.size) / self.samplingRate
        with np.errstate(divide='ignore'):
            level = 20 * np.log10(np.abs(ir) / np.max(np.abs(ir)))
            energy = np.cumsum(ir[::-1]**2)[::-1]
            decay = 10 * np.log10(energy / energy[0])
        self._response.set_data(time, level)
        self._decay.set_data(time, decay)
        for axes in (self.responseAxes, self.decayAxes):
            axes.set_xlim(0, time[-1])
        self.decayAxes.set_title('T20 of the model: %.2f s'
                                 % self.reverberationTime, fontsize=9)

    def sound(self):
        dry = dry_signal(self.samplingRate)
        if self.values['listen'] == 'dry':
            return dry, self.samplingRate
        return auralize(dry, self.response()), self.samplingRate
