# -*- coding: utf-8 -*-
"""
Loudspeaker crossovers: the filters that split the signal between the
drivers, and what their sum does.

A two-way crossover sends the low frequencies to the woofer and the high
ones to the tweeter. What matters is the sum of the two at the listener,
and it depends on the phase between them at the crossover frequency:

    * Butterworth filters of odd order are 90 degrees apart, each 3 dB
      down at the crossover. Their sum has a flat magnitude, with the
      phase of an all-pass filter, and a radiation lobe that tilts off
      the axis;
    * Butterworth filters of even order are 180 or 360 degrees apart.
      Those of order 2 cancel at the crossover unless one driver is
      inverted, and then the sum has a 3 dB bump;
    * Linkwitz-Riley filters are two Butterworth filters in series,
      each 6 dB down at the crossover and in phase with the other (the
      order 2, with one driver inverted). Their sum is flat and the lobe
      points along the axis, which is why they are the usual choice.

All of that assumes that the two sounds leave from the same point. A
tweeter in front of or behind the acoustic centre of the woofer adds a
delay, which turns the phase at the crossover and digs a dip in the sum.
`alignment_delay` gives the delay that puts them back in line.

Reference: S. H. Linkwitz, "Active crossover networks for noncoincident
drivers", J. Audio Eng. Soc. 24 (1976). The properties stated here are
checked by the tests, on the filters themselves.

Available functions and window:

    >>> pytta.crossover.design(kind, frequency, samplingRate)
    >>> pytta.crossover.responses(low, high, frequency, samplingRate)
    >>> pytta.crossover.split(signal, low, high)
    >>> pytta.crossover.alignment_delay(offset)
    >>> pytta.crossover.CrossoverPanel()
"""

import numpy as np
import scipy.signal as ss

from .edu._demo import SIGNALS, SoundDemo


__all__ = ['KINDS', 'design', 'responses', 'split', 'alignment_delay',
           'CrossoverPanel']

#: Crossover types: family and order of each branch.
KINDS = {'Butterworth 1': ('butterworth', 1),
         'Butterworth 2': ('butterworth', 2),
         'Butterworth 3': ('butterworth', 3),
         'Linkwitz-Riley 2': ('linkwitz-riley', 2),
         'Linkwitz-Riley 4': ('linkwitz-riley', 4),
         'Linkwitz-Riley 8': ('linkwitz-riley', 8)}


def design(kind, frequency, samplingRate):
    """
    Low-pass and high-pass filters of a two-way crossover.

    Parameters (default), (type):
    ------------------------------

        * kind (), (str):
            one of `KINDS`, e.g. 'Linkwitz-Riley 4': the family and the
            order of each branch, with slopes of 6 dB per octave for
            each order;

        * frequency (), (float):
            crossover frequency, in Hz;

        * samplingRate (), (int):
            sampling rate, in Hz;

    Return (type):
    --------------

        * low (ndarray), high (ndarray):
            the two filters as second-order sections, for
            `scipy.signal.sosfilt` or `split`.
    """
    if kind not in KINDS:
        raise ValueError("'kind' is one of %s." % sorted(KINDS))
    family, order = KINDS[kind]
    branches = []
    for band in ('lowpass', 'highpass'):
        if family == 'butterworth':
            sos = ss.butter(order, frequency, band, fs=samplingRate,
                            output='sos')
        else:
            half = ss.butter(order // 2, frequency, band, fs=samplingRate,
                             output='sos')
            sos = np.vstack([half, half])
        branches.append(sos)
    return branches[0], branches[1]


def responses(low, high, frequency, samplingRate, delay=0., invert=False):
    """
    Frequency responses of the two branches and of their sum on the
    axis.

    Parameters (default), (type):
    ------------------------------

        * low, high (), (ndarray):
            filters from `design`;

        * frequency (), (array-like):
            frequencies, in Hz;

        * samplingRate (), (int):
            sampling rate, in Hz;

        * delay (0.), (float):
            extra delay of the high branch, in seconds: positive for a
            tweeter farther from the listener than the woofer, negative
            for one that is closer;

        * invert (False), (bool):
            True inverts the polarity of the high branch;

    Return (type):
    --------------

        * result (dict):
            complex 'low', 'high' and 'sum', at each frequency.
    """
    frequency = np.asarray(frequency, dtype=float)
    _, lowResponse = ss.sosfreqz(low, frequency, fs=samplingRate)
    _, highResponse = ss.sosfreqz(high, frequency, fs=samplingRate)
    highResponse = highResponse * np.exp(-2j * np.pi * frequency * delay) \
        * (-1. if invert else 1.)
    return {'low': lowResponse, 'high': highResponse,
            'sum': lowResponse + highResponse}


def split(signal, low, high, invert=False):
    """
    Pass a signal through the two branches of a crossover.

    Return (type):
    --------------

        * woofer (ndarray), tweeter (ndarray):
            the signal for each driver. Their sum is the signal through
            the sum response of the crossover.
    """
    signal = np.asarray(signal, dtype=float)
    return ss.sosfilt(low, signal), \
        (-1. if invert else 1.) * ss.sosfilt(high, signal)


def alignment_delay(offset, speedOfSound=343.):
    """
    Delay, in seconds, that lines up two drivers whose acoustic centres
    are `offset` metres apart along the listening axis: offset / c. It
    is applied to the driver that is closer to the listener.
    """
    return offset / speedOfSound


class CrossoverPanel(SoundDemo):
    """
    The two branches of a crossover and their sum, as the type, the
    crossover frequency, the polarity and the position of the tweeter
    change. The Play button plays the signal chosen, or a WAV file
    loaded at the foot of the window, through the woofer branch, the
    tweeter branch, or their sum with the delay and the polarity set.
    """

    title = 'Loudspeaker crossover'
    figureSize = (10.5, 7)
    sliders = (('frequency', 'Crossover frequency [Hz]', 200., 6000.,
                2000., 50.),
               ('offset', 'Tweeter behind the woofer [mm]', -100., 100.,
                0., 1.))
    choices = (('kind', 'Type', ('Linkwitz-Riley 4', 'Linkwitz-Riley 2',
                                 'Linkwitz-Riley 8', 'Butterworth 1',
                                 'Butterworth 2', 'Butterworth 3')),
               ('polarity', 'Tweeter polarity', ('normal', 'inverted')),
               ('listen', 'Listen to', ('sum', 'woofer', 'tweeter')),
               ('signal', 'Signal', ('pink noise',) + tuple(
                   kind for kind in SIGNALS if kind != 'pink noise')))
    samplingRate = 96000
    figureSize = (10.5, 8)
    #: Sampling rate of what is played, in Hz.
    playRate = 48000

    def build(self, area):
        grid = area.subgridspec(2, 1, hspace=0.38, height_ratios=(2, 1))
        self.levelAxes = self.figure.add_subplot(grid[0])
        self.phaseAxes = self.figure.add_subplot(grid[1])

    def draw(self):
        fs = self.samplingRate
        frequency = np.geomspace(20., 20000., 600)
        low, high = design(self.values['kind'], self.values['frequency'], fs)
        result = responses(
            low, high, frequency, fs,
            delay=alignment_delay(self.values['offset'] / 1000.),
            invert=self.values['polarity'] == 'inverted')
        with np.errstate(divide='ignore'):
            level = {key: 20 * np.log10(np.abs(value))
                     for key, value in result.items()}
        self.frequency, self.level = frequency, level
        #: Largest departure of the sum from 0 dB, in dB.
        self.ripple = float(np.max(np.abs(level['sum'])))
        axes = self.levelAxes
        axes.clear()
        axes.semilogx(frequency, level['low'], 'C0--', label='woofer')
        axes.semilogx(frequency, level['high'], 'C1--', label='tweeter')
        axes.semilogx(frequency, level['sum'], 'k', linewidth=1.8,
                      label='sum')
        axes.set_ylim(-36, 9)
        axes.set_xlabel('Frequency [Hz]')
        axes.set_ylabel('Level [dB]')
        axes.legend(loc='lower center', ncol=3, fontsize=8)
        axes = self.phaseAxes
        axes.clear()
        difference = np.degrees(np.angle(result['high'] / result['low']))
        axes.semilogx(frequency, difference, color='C3')
        axes.set_ylim(-190, 190)
        axes.set_xlabel('Frequency [Hz]')
        axes.set_ylabel('Phase between drivers [deg]')

    def sound(self):
        fs = self.playRate
        low, high = design(self.values['kind'], self.values['frequency'], fs)
        woofer, tweeter = split(self.source(fs), low, high,
                                invert=self.values['polarity'] == 'inverted')
        # The tweeter behind the woofer arrives later, by whole samples.
        shift = int(round(alignment_delay(self.values['offset'] / 1000.)
                          * fs))
        if shift > 0:
            tweeter = np.concatenate([np.zeros(shift), tweeter[:-shift]])
        elif shift < 0:
            woofer = np.concatenate([np.zeros(-shift), woofer[:shift]])
        played = {'sum': woofer + tweeter, 'woofer': woofer,
                  'tweeter': tweeter}[self.values['listen']]
        return 0.3 * played, fs

