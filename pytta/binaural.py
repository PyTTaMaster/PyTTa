# -*- coding: utf-8 -*-
"""
Binaural hearing: the two cues by which a sound is located to the left
or to the right, and sound rendered for headphones with them.

A sound from one side reaches the far ear later and weaker. The delay,
the interaural time difference (ITD), is at most some 0.7 ms and is the
cue at low frequencies. The loss, the interaural level difference
(ILD), comes from the shadow of the head and grows with frequency: a
few decibels at 500 Hz and 20 dB or more at some kilohertz. Both are
held by the pair of head-related impulse responses (HRIR) of a
direction, one for each ear.

    * `itd` and `ild` read the two cues from a pair of HRIRs, measured
      or modelled;
    * `woodworth_itd` is the ITD of a rigid sphere for a far source,
      (a / c)(theta + sin(theta));
    * `spherical_head_hrir` is a pair of HRIRs of a rigid sphere without
      pinnae: the delay of Woodworth and a first-order filter for the
      shadow of the head. It gives the left-right cues, and none of the
      cues of the pinna that tell up from down and front from back, so
      it sounds inside the head or on the line between the ears;
    * `render` plays a signal through a pair of HRIRs, and `pan` does
      it with the sphere;
    * `interpolate_hrir` gives a direction between two measured ones:
      the two responses are lined up in time before they are mixed, and
      the delay is interpolated apart, which avoids the comb filter of
      mixing them as they are.

The head shadow filter is the one of the structural model of Brown and
Duda (1998), "A structural model for binaural sound synthesis", IEEE
Trans. Speech Audio Process. 6, written from memory of the paper. The
ITD of the sphere is the classical formula of Woodworth.

For measured HRIRs, #83 of this repository reads SOFA files; the
functions here take the responses as arrays.

Available functions and window:

    >>> pytta.binaural.woodworth_itd(azimuth)
    >>> pytta.binaural.spherical_head_hrir(azimuth, samplingRate)
    >>> pytta.binaural.itd(left, right, samplingRate)
    >>> pytta.binaural.ild(left, right, samplingRate)
    >>> pytta.binaural.render(signal, left, right)
    >>> pytta.binaural.pan(signal, azimuth, samplingRate)
    >>> pytta.binaural.interpolate_hrir(first, second, weight, samplingRate)
    >>> pytta.binaural.BinauralPanel()
"""

import numpy as np
import scipy.signal as ss

from .edu._demo import SIGNALS, SoundDemo


__all__ = ['woodworth_itd', 'spherical_head_hrir', 'itd', 'ild', 'render',
           'pan', 'interpolate_hrir', 'BinauralPanel']


def _incidence(azimuth):
    # Angle between the source and each ear, in radians, for a source
    # in the horizontal plane at `azimuth` degrees, positive to the
    # right. The ears are at -90 (left) and +90 (right).
    azimuth = np.radians(azimuth)
    return np.arccos(np.clip(np.sin(-azimuth), -1, 1)), \
        np.arccos(np.clip(np.sin(azimuth), -1, 1))


def woodworth_itd(azimuth, radius=0.0875, speedOfSound=343.):
    """
    Interaural time difference of a rigid sphere for a far source, in
    seconds: (a / c)(theta + sin(theta)), positive when the right ear
    hears first.

    Parameters (default), (type):
    ------------------------------

        * azimuth (), (float | array-like):
            direction of the source, in degrees from the front,
            positive to the right, from -90 to 90;

        * radius (0.0875), (float):
            radius a of the head, in metres;

        * speedOfSound (343.), (float):
            in m/s.
    """
    theta = np.radians(np.asarray(azimuth, dtype=float))
    return radius / speedOfSound * (theta + np.sin(theta))


def _ear(incidence, samplingRate, numSamples, radius, speedOfSound):
    # Delay: straight to an ear in sight, around the sphere to one in
    # the shadow, relative to the centre of the head and shifted so
    # that it is never negative.
    if incidence < np.pi / 2:
        delay = -radius / speedOfSound * np.cos(incidence)
    else:
        delay = radius / speedOfSound * (incidence - np.pi / 2)
    delay += radius / speedOfSound
    frequency = np.fft.rfftfreq(numSamples, 1 / samplingRate)
    # Head shadow: a first-order shelf, +6 dB at high frequencies for
    # an ear facing the source and a loss for one in the shadow.
    alpha = 1.05 + 0.95 * np.cos(incidence * 180. / 150.)
    w0 = speedOfSound / radius
    jw = 2j * np.pi * frequency
    shadow = (1 + alpha * jw / (2 * w0)) / (1 + jw / (2 * w0))
    # A little time before the response, for the fractional delay.
    lead = 16 / samplingRate
    # A smooth roll-off over the top fifth of the band, without which
    # the delay of a fraction of a sample rings.
    top = np.clip((frequency / (samplingRate / 2) - 0.8) / 0.2, 0., 1.)
    spectrum = shadow * np.exp(-jw * (delay + lead)) \
        * np.cos(0.5 * np.pi * top)**2
    return np.fft.irfft(spectrum, numSamples)


def spherical_head_hrir(azimuth, samplingRate, numSamples=256,
                        radius=0.0875, speedOfSound=343.):
    """
    Head-related impulse responses of a rigid sphere for a far source
    in the horizontal plane.

    Parameters (default), (type):
    ------------------------------

        * azimuth (), (float):
            direction of the source, in degrees from the front,
            positive to the right. Directions behind, beyond 90
            degrees, give the same as their mirror in front;

        * samplingRate (), (int):
            sampling rate, in Hz;

        * numSamples (256), (int):
            length of each response;

        * radius (0.0875), (float), speedOfSound (343.), (float):
            radius of the head, in metres, and speed of sound, in m/s;

    Return (type):
    --------------

        * left (ndarray), right (ndarray):
            the response of each ear.
    """
    leftAngle, rightAngle = _incidence(azimuth)
    return (_ear(leftAngle, samplingRate, numSamples, radius, speedOfSound),
            _ear(rightAngle, samplingRate, numSamples, radius, speedOfSound))


def itd(left, right, samplingRate, maxFrequency=1500., interpolation=32):
    """
    Interaural time difference of a pair of responses, in seconds, from
    the peak of their cross-correlation below `maxFrequency`, the range
    in which the ear uses the delay. Positive when the right ear is
    first.
    """
    left = np.asarray(left, dtype=float)
    right = np.asarray(right, dtype=float)
    sos = ss.butter(4, maxFrequency, fs=samplingRate, output='sos')
    size = 2 * max(left.size, right.size)
    cross = np.fft.rfft(ss.sosfilt(sos, left, axis=0), size) \
        * np.conj(np.fft.rfft(ss.sosfilt(sos, right, axis=0), size))
    fine = interpolation * size
    correlation = np.fft.irfft(cross, fine)
    limit = int(0.001 * samplingRate * interpolation)
    correlation = np.concatenate([correlation[-limit:],
                                  correlation[:limit + 1]])
    return float((np.argmax(correlation) - limit)
                 / (samplingRate * interpolation))


def ild(left, right, samplingRate, band=None):
    """
    Interaural level difference of a pair of responses, in dB, positive
    when the right ear is louder.

    Parameters (default), (type):
    ------------------------------

        * left, right (), (array-like):
            the response of each ear;

        * samplingRate (), (int):
            sampling rate, in Hz;

        * band (None), (tuple):
            lower and upper frequencies, in Hz, for one value over a
            band. None gives it along frequency;

    Return (type):
    --------------

        * difference (float), or frequency (ndarray) and difference
          (ndarray) when `band` is None.
    """
    size = max(len(left), len(right))
    leftPower = np.abs(np.fft.rfft(left, size))**2
    rightPower = np.abs(np.fft.rfft(right, size))**2
    frequency = np.fft.rfftfreq(size, 1 / samplingRate)
    if band is None:
        with np.errstate(divide='ignore', invalid='ignore'):
            return frequency, 10 * np.log10(rightPower / leftPower)
    inside = (frequency >= band[0]) & (frequency <= band[1])
    return float(10 * np.log10(np.sum(rightPower[inside])
                               / np.sum(leftPower[inside])))


def render(signal, left, right):
    """
    A signal through a pair of head-related impulse responses.

    Return (type):
    --------------

        * stereo (ndarray):
            (samples, 2), left and right, for headphones, with the
            length of the signal plus that of the responses less one.
    """
    signal = np.asarray(signal, dtype=float)
    return np.column_stack([ss.fftconvolve(signal, left),
                            ss.fftconvolve(signal, right)])


def pan(signal, azimuth, samplingRate, **options):
    """A signal placed at an azimuth with the responses of the sphere
    of `spherical_head_hrir`."""
    return render(signal, *spherical_head_hrir(azimuth, samplingRate,
                                               **options))


def _lag(first, second, interpolation=32):
    # Delay of `second` with respect to `first`, in samples and to a
    # fraction of one, from the peak of their cross-correlation.
    size = 2 * len(first)
    cross = np.fft.rfft(second, size) * np.conj(np.fft.rfft(first, size))
    correlation = np.fft.irfft(cross, interpolation * size)
    peak = int(np.argmax(correlation))
    if peak > correlation.size // 2:
        peak -= correlation.size
    return peak / interpolation


def _shift(response, samples):
    spectrum = np.fft.rfft(response)
    frequency = np.fft.rfftfreq(len(response))
    return np.fft.irfft(spectrum * np.exp(-2j * np.pi * frequency * samples),
                        len(response))


def interpolate_hrir(first, second, weight, samplingRate):
    """
    Response between two measured ones, for one ear.

    Parameters (default), (type):
    ------------------------------

        * first, second (), (array-like):
            responses of the same ear for two neighbouring directions,
            of the same length;

        * weight (), (float):
            0 gives the first, 1 the second, 0.5 half way;

        * samplingRate (), (int):
            sampling rate, in Hz;

    Return (type):
    --------------

        * response (ndarray):
            the two responses lined up by their cross-correlation and
            mixed, then delayed by the same fraction of the delay
            between them. `samplingRate` is kept for the interface and
            is not used.
    """
    first = np.asarray(first, dtype=float)
    second = np.asarray(second, dtype=float)
    if first.size != second.size:
        raise ValueError("The two responses must have the same length.")
    lag = _lag(first, second)
    aligned = (1 - weight) * first + weight * _shift(second, -lag)
    return _shift(aligned, weight * lag)


class BinauralPanel(SoundDemo):
    """
    A source moved around a spherical head: the response of each ear,
    the interaural level difference along frequency, and the
    interaural time difference against the formula of Woodworth. The
    Play button plays the signal chosen from that direction, for
    headphones: a noise burst, pink noise, clicks, a made-up voice,
    music, a sweep, or a WAV file loaded at the foot of the window.
    """

    title = 'Binaural cues'
    figureSize = (10.5, 7)
    sliders = (('azimuth', 'Direction of the source [deg]', -90., 90., 45.,
                1.),
               ('radius', 'Radius of the head [cm]', 6., 11., 8.75, 0.25))
    choices = (('signal', 'Signal', SIGNALS),)
    samplingRate = 44100

    def build(self, area):
        grid = area.subgridspec(2, 2, hspace=0.42, wspace=0.28)
        self.responseAxes = self.figure.add_subplot(grid[0, :])
        self.levelAxes = self.figure.add_subplot(grid[1, 0])
        self.timeAxes = self.figure.add_subplot(grid[1, 1])

    def draw(self):
        fs = self.samplingRate
        radius = self.values['radius'] / 100.
        left, right = spherical_head_hrir(self.values['azimuth'], fs,
                                          radius=radius)
        self.itd = itd(left, right, fs)
        self.ild = ild(left, right, fs, (2000., 8000.))
        time = 1000 * np.arange(left.size) / fs
        axes = self.responseAxes
        axes.clear()
        axes.plot(time, left, color='C0', label='left ear')
        axes.plot(time, right, color='C3', label='right ear')
        axes.set_xlim(0, 2.5)
        axes.set_xlabel('Time [ms]')
        axes.set_ylabel('Response')
        axes.legend(loc='upper right', fontsize=8)
        axes.set_title('ITD %.0f us, ILD from 2 to 8 kHz %.1f dB'
                       % (1e6 * self.itd, self.ild), fontsize=9)
        frequency, difference = ild(left, right, fs)
        axes = self.levelAxes
        axes.clear()
        keep = (frequency >= 100) & (frequency <= 16000)
        axes.semilogx(frequency[keep], difference[keep], color='C2')
        axes.set_ylim(-25, 25)
        axes.set_xlabel('Frequency [Hz]')
        axes.set_ylabel('Level difference [dB]')
        angles = np.arange(-90., 91., 5.)
        axes = self.timeAxes
        axes.clear()
        axes.plot(angles, 1e6 * woodworth_itd(angles, radius), color='0.6',
                  linewidth=3, label='Woodworth')
        axes.plot(self.values['azimuth'], 1e6 * self.itd, 'o', color='C3',
                  label='from the responses')
        axes.set_xlabel('Direction [deg]')
        axes.set_ylabel('Time difference [us]')
        axes.legend(loc='upper left', fontsize=8)

    def sound(self):
        return 0.3 * pan(self.source(self.samplingRate),
                         self.values['azimuth'], self.samplingRate,
                         radius=self.values['radius'] / 100.), \
            self.samplingRate
