# -*- coding: utf-8 -*-
"""
Stage support: how well musicians hear themselves and each other on a
platform (ISO 3382-1:2009, Annex C).

The source and the microphone are on the platform, 1 m apart, and the
energy that the hall and the platform enclosure send back is compared
with the direct sound:

    ST_Early = 10 lg(E(20 to 100 ms) / E(0 to 10 ms))      (C.1)
    ST_Late  = 10 lg(E(100 to 1000 ms) / E(0 to 10 ms))    (C.2)

with t = 0 at the arrival of the direct sound, whose 10 ms include the
floor reflection. Early support relates to ensemble, the ease of
hearing the other players, and late support to the reverberance that
the musician hears. Typical values on concert platforms lie between
-24 and -8 dB for the early and between -24 and -10 dB for the late
one.

The standard asks for the average of the octave bands from 250 Hz to
2 kHz; these functions work on the response as given, so filter it
first for band values.

Available functions and window:

    >>> pytta.stage.support(ir, samplingRate)
    >>> pytta.stage.StagePanel()
"""

import numpy as np

from .edu._demo import SoundDemo


__all__ = ['support', 'StagePanel']


def _energy(ir, samplingRate, start, stop):
    return np.sum(ir[int(round(start * samplingRate)):
                     int(round(stop * samplingRate))]**2)


def support(ir, samplingRate, startTime=None):
    """
    Early and late support of an impulse response measured on a stage
    at 1 m from the source.

    Parameters (default), (type):
    ------------------------------

        * ir (), (array-like):
            impulse response, one channel;

        * samplingRate (), (int):
            sampling rate, in Hz;

        * startTime (None), (float):
            arrival of the direct sound, in seconds. None takes the
            first sample within 20 dB of the highest one;

    Return (type):
    --------------

        * result (dict):
            'early' (ST_Early), 'late' (ST_Late) and 'total', the two
            together from 20 ms to 1 s, in dB, and 'startTime'. A
            response shorter than 1 s after the direct sound gives the
            late support of what it has.
    """
    ir = np.asarray(ir, dtype=float)
    if startTime is None:
        startTime = np.argmax(np.abs(ir) >= 0.1 * np.max(np.abs(ir))) \
            / samplingRate
    ir = ir[int(round(startTime * samplingRate)):]
    direct = _energy(ir, samplingRate, 0., 0.010)
    early = _energy(ir, samplingRate, 0.020, 0.100)
    late = _energy(ir, samplingRate, 0.100, 1.000)
    with np.errstate(divide='ignore'):
        return {'early': float(10 * np.log10(early / direct)),
                'late': float(10 * np.log10(late / direct)),
                'total': float(10 * np.log10((early + late) / direct)),
                'startTime': float(startTime)}


class StagePanel(SoundDemo):
    """
    A model of a stage: the direct sound at 1 m, the reflection of the
    floor, one from a shell behind the players, and the reverberation
    of the hall. The parts of the response that enter each support are
    shaded. A more reflective shell raises the early support, as long
    as its reflection arrives after 20 ms: closer than 3.9 m it falls
    before the window and is not counted. A longer and louder
    reverberation raises the late support.

    With 'measured file' chosen, the supports are those of an impulse
    response loaded from a WAV file at the foot of the window, measured
    on a stage at 1 m from the source, in place of the model.
    """

    title = 'Stage support'
    figureSize = (10.5, 6.5)
    sliders = (('distance', 'Distance to the shell [m]', 2., 15., 5., 0.5),
               ('reflection', 'Reflection of the shell', 0., 1., 0.7, 0.05),
               ('reverberation', 'Reverberation time [s]', 0.5, 3., 1.8,
                0.1),
               ('level', 'Level of the reverberation [dB]', -40., -10.,
                -24., 1.))
    choices = (('response', 'Response', ('model', 'measured file')),)
    samplingRate = 16000
    soundDuration = 3.

    def build(self, area):
        self.axes = self.figure.add_subplot(area)

    def response(self):
        """The impulse response of the stage of the panel."""
        fs = self.samplingRate
        ir = np.zeros(int(1.6 * fs))

        def arrive(path, gain):
            ir[int(round((path - 1.) / 343. * fs))] += gain / path

        arrive(1., 1.)
        # Source and microphone 1 m above the floor.
        arrive(np.sqrt(1. + 2.**2), 0.9)
        # A shell behind the players: there and back.
        arrive(2 * self.values['distance'], self.values['reflection'])
        rng = np.random.default_rng(0)
        time = np.arange(ir.size) / fs
        tail = rng.standard_normal(ir.size) \
            * 10**(-3 * time / self.values['reverberation'])
        tail[time < 0.03] = 0.
        # The level is that of the whole tail over the direct sound.
        tail *= 10**(self.values['level'] / 20) / np.sqrt(np.sum(tail**2))
        return ir + tail

    def load_sound(self, fileName):
        SoundDemo.load_sound(self, fileName)
        self.set(response='measured file')

    def draw(self):
        fs = self.samplingRate
        ir = self.response()
        self.result = support(ir, fs, startTime=0.)
        measured = self.loaded() if self.values['response'] \
            == 'measured file' else None
        if measured is not None:
            # The response of the file, at its own sampling rate, from
            # the arrival of its direct sound.
            fs = self._loaded[1]
            self.result = support(measured, fs)
            ir = measured[int(round(self.result['startTime'] * fs)):]
            ir = ir / np.max(np.abs(ir))
        time = 1000 * np.arange(ir.size) / fs
        axes = self.axes
        axes.clear()
        with np.errstate(divide='ignore'):
            axes.plot(time, 20 * np.log10(np.abs(ir)), color='0.35',
                      linewidth=0.6)
        for start, stop, colour, label in (
                (0, 10, 'C3', 'direct'), (20, 100, 'C2', 'early'),
                (100, 1000, 'C0', 'late')):
            axes.axvspan(max(start, 0.8), stop, color=colour, alpha=0.18,
                         label=label)
        axes.set_xscale('log')
        axes.set_xlim(0.8, 1500)
        axes.set_ylim(-80, 5)
        axes.set_xlabel('Time after the direct sound [ms]')
        axes.set_ylabel('Level [dB]')
        axes.legend(loc='upper right', fontsize=8, ncol=3)
        axes.set_title('ST Early %.1f dB, ST Late %.1f dB'
                       % (self.result['early'], self.result['late']),
                       fontsize=9)
