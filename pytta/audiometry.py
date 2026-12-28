# -*- coding: utf-8 -*-
"""
Pure-tone audiometry: the procedure that finds a hearing threshold, the
audiogram, and what is read from it.

    * `ascending_method` runs the manual procedure of ISO 8253-1, 6.2.3:
      the level goes down 10 dB after each response and up in steps of
      5 dB until the next one, and the threshold is the level at which
      three responses occur out of at most five ascents (two out of
      three in the shortened version). The listener is any function
      that says whether a tone at a level was heard, so the same
      procedure runs with a simulated listener or with a person at an
      audiometer;
    * `simulated_listener` is such a function, with a threshold and a
      spread of the responses around it;
    * `pure_tone_average` is the mean of the thresholds at chosen
      frequencies, the usual single number of an audiogram;
    * `hearing_loss_filter` attenuates a sound by the hearing levels of
      an audiogram, to let a normal listener hear how soft sounds drop
      out. It models the raised threshold only: the abnormal growth of
      loudness, the poorer frequency resolution and the distortion of a
      real hearing loss are not in it, so it understates the loss;
    * `plot_audiogram` draws an audiogram with the conventional
      symbols: frequency from left to right, hearing level growing
      downward, circles for the right ear and crosses for the left.

Hearing levels are in dB HL, relative to the normal threshold at each
frequency. This module does not convert them into sound pressure in an
earphone, which needs the reference thresholds of the earphone and its
coupler (ISO 389-1, -2 or -8).

The procedure was read in BS EN ISO 8253-1:2010.

Available functions and window:

    >>> pytta.audiometry.simulated_listener(threshold, spread)
    >>> pytta.audiometry.ascending_method(listener, start)
    >>> pytta.audiometry.pure_tone_average(frequencies, thresholds)
    >>> pytta.audiometry.hearing_loss_filter(frequencies, thresholds,
    ...                                      samplingRate)
    >>> pytta.audiometry.plot_audiogram(axes, frequencies, right, left)
    >>> pytta.audiometry.AudiometryPanel()
"""

import numpy as np
import scipy.signal as ss

from .edu._demo import SIGNALS, SoundDemo


__all__ = ['FREQUENCIES', 'simulated_listener', 'ascending_method',
           'pure_tone_average', 'hearing_loss_filter', 'plot_audiogram',
           'AudiometryPanel']

#: Audiometric frequencies, in Hz.
FREQUENCIES = np.array([125., 250., 500., 1000., 2000., 3000., 4000.,
                        6000., 8000.])


def simulated_listener(threshold, spread=2., seed=None):
    """
    A listener for the procedures: a function of the level that returns
    True when the tone is heard.

    Parameters (default), (type):
    ------------------------------

        * threshold (), (float):
            level at which the tone is heard half of the times, in dB;

        * spread (2.), (float):
            standard deviation of the internal threshold from one
            presentation to the next, in dB. 0 gives a listener that
            always answers the same;

        * seed (None), (int):
            seed of the random responses;

    Return (type):
    --------------

        * respond (function):
            respond(level) -> bool.
    """
    rng = np.random.default_rng(seed)

    def respond(level):
        return bool(level >= threshold + spread * rng.standard_normal())
    return respond


def ascending_method(listener, start=40., shortened=False, lowest=-10.,
                     highest=120.):
    """
    Hearing threshold by the ascending method of ISO 8253-1, 6.2.3.2.

    Parameters (default), (type):
    ------------------------------

        * listener (), (function):
            listener(level) -> True when the tone was heard;

        * start (40.), (float):
            level of the first tone, in dB HL. The standard starts
            10 dB below the lowest response of the familiarization;

        * shortened (False), (bool):
            True stops at two responses at the same level out of three
            ascents, in place of three out of five;

        * lowest (-10.), (float), highest (120.), (float):
            limits of the audiometer, in dB HL;

    Return (type):
    --------------

        * result (dict):

            - 'threshold': hearing threshold level, in dB HL, or None
              when the listener did not respond at the highest level;
            - 'levels': level of every tone presented, in order;
            - 'responses': whether each one was heard;
            - 'ascents': the level of the response that ended each
              ascent;
            - 'reliable': False when those levels span more than 10 dB,
              which the standard takes as a doubtful test.
    """
    needed, most = (2, 3) if shortened else (3, 5)
    levels, responses, ascents = [], [], []

    def present(level):
        heard = listener(level)
        levels.append(level)
        responses.append(heard)
        return heard

    def ascend(level):
        # 5 dB steps up until a response; None above the audiometer.
        while not present(level):
            level += 5.
            if level > highest:
                return None
        return level

    level = ascend(max(start, lowest))
    if level is None:
        return {'threshold': None, 'levels': levels, 'responses': responses,
                'ascents': ascents, 'reliable': False}
    threshold = None
    while threshold is None:
        series = []
        while len(series) < most and threshold is None:
            # 10 dB down until no response, then up in 5 dB steps.
            while level > lowest and present(level - 10.):
                level -= 10.
            level = ascend(max(level - 10., lowest) + 5.)
            if level is None:
                break
            series.append(level)
            ascents.append(level)
            values, counts = np.unique(series, return_counts=True)
            if np.max(counts) >= needed:
                threshold = float(values[np.argmax(counts)])
        if level is None:
            break
        if threshold is None:
            # No level reached the count: 10 dB above the last response
            # and the procedure again.
            level = min(level + 10., highest)
            if len(ascents) > 6 * most:
                break
    return {'threshold': threshold, 'levels': levels, 'responses': responses,
            'ascents': ascents,
            'reliable': bool(ascents and np.ptp(ascents) <= 10.)}


def pure_tone_average(frequencies, thresholds,
                      average=(500., 1000., 2000., 4000.)):
    """
    Mean of the hearing threshold levels at chosen frequencies.

    Parameters (default), (type):
    ------------------------------

        * frequencies (), (array-like):
            frequencies of the audiogram, in Hz;

        * thresholds (), (array-like):
            hearing threshold levels at them, in dB HL;

        * average (500., 1000., 2000., 4000.), (tuple):
            frequencies averaged. The four given are a usual choice;
            500, 1000 and 2000 Hz is another;

    Return (type):
    --------------

        * mean (float):
            in dB HL.
    """
    frequencies = np.asarray(frequencies, dtype=float)
    thresholds = np.asarray(thresholds, dtype=float)
    picked = []
    for frequency in average:
        found = np.flatnonzero(np.isclose(frequencies, frequency))
        if found.size == 0:
            raise ValueError("The audiogram has no value at %g Hz."
                             % frequency)
        picked.append(thresholds[found[0]])
    return float(np.mean(picked))


def hearing_loss_filter(frequencies, thresholds, samplingRate,
                        numTaps=513):
    """
    Linear-phase FIR filter that attenuates each frequency by the
    hearing level of an audiogram there.

    Parameters (default), (type):
    ------------------------------

        * frequencies (), (array-like):
            frequencies of the audiogram, in Hz, rising;

        * thresholds (), (array-like):
            hearing threshold levels at them, in dB HL. Negative
            values are taken as 0;

        * samplingRate (), (int):
            sampling rate, in Hz;

        * numTaps (513), (int):
            length of the filter, odd;

    Return (type):
    --------------

        * taps (ndarray):
            impulse response, to convolve with a sound. Between the
            frequencies of the audiogram the attenuation is
            interpolated on a logarithmic frequency axis, and held
            outside them.
    """
    frequencies = np.asarray(frequencies, dtype=float)
    loss = np.maximum(np.asarray(thresholds, dtype=float), 0.)
    grid = np.linspace(0., samplingRate / 2, 512)
    attenuation = np.interp(np.log(np.maximum(grid, frequencies[0])),
                            np.log(frequencies), loss)
    return ss.firwin2(numTaps, grid, 10**(-attenuation / 20),
                      fs=samplingRate)


def plot_audiogram(axes, frequencies, right=None, left=None):
    """
    Draw an audiogram on matplotlib axes, with the conventional layout:
    logarithmic frequency, hearing level growing downward from -10 to
    120 dB HL, red circles for the right ear and blue crosses for the
    left.
    """
    frequencies = np.asarray(frequencies, dtype=float)
    if right is not None:
        axes.plot(frequencies, right, 'o-', color='C3', markersize=9,
                  markerfacecolor='none', label='right ear')
    if left is not None:
        axes.plot(frequencies, left, 'x--', color='C0', markersize=9,
                  label='left ear')
    axes.set_xscale('log')
    axes.set_xticks([125, 250, 500, 1000, 2000, 4000, 8000])
    axes.set_xticklabels(['125', '250', '500', '1k', '2k', '4k', '8k'])
    axes.minorticks_off()
    axes.set_xlim(100, 10000)
    axes.set_ylim(120, -10)
    axes.set_yticks(np.arange(-10, 121, 10))
    axes.grid(True, alpha=0.3)
    axes.set_xlabel('Frequency [Hz]')
    axes.set_ylabel('Hearing level [dB HL]')
    if right is not None or left is not None:
        axes.legend(loc='lower left', fontsize=8)


#: Audiograms of the panel, in dB HL at `FREQUENCIES`.
SHAPES = {
    'normal': [5, 5, 5, 0, 5, 5, 10, 10, 10],
    'sloping, as with age': [10, 10, 15, 20, 35, 45, 55, 65, 70],
    'notch at 4 kHz, as with noise': [5, 5, 10, 10, 15, 35, 55, 40, 20],
    'flat, as conductive': [40, 40, 40, 35, 35, 35, 40, 40, 40],
}


class AudiometryPanel(SoundDemo):
    """
    An audiometer with a simulated listener. The ascending method runs
    at every frequency, and the audiogram found is drawn over the true
    one of the listener; below it, the track of levels at one
    frequency, with the tones heard and not heard. A less consistent
    listener makes the track longer and the audiogram less exact.

    The Play button plays the signal chosen, or a WAV file loaded at
    the foot of the window, attenuated at each frequency by the hearing
    levels of the audiogram found: what that hearing lets through of a
    sound, as far as the raised threshold goes. It understates a real
    loss, which also distorts.
    """

    title = 'Pure-tone audiometry'
    figureSize = (10.5, 7.5)
    sliders = (('spread', 'Inconsistency of the listener [dB]', 0., 8., 2.,
                0.5),
               ('track', 'Frequency of the track shown [Hz]', 125., 8000.,
                1000., 125.))
    choices = (('hearing', 'Hearing', tuple(SHAPES)),
               ('method', 'Procedure', ('three of five', 'two of three')),
               ('signal', 'Signal', ('speech-like',) + tuple(
                   kind for kind in SIGNALS if kind != 'speech-like')))
    figureSize = (10.5, 8.5)
    #: Sampling rate of what is played, in Hz.
    playRate = 32000

    def build(self, area):
        grid = area.subgridspec(2, 1, hspace=0.38, height_ratios=(2, 1))
        self.audiogramAxes = self.figure.add_subplot(grid[0])
        self.trackAxes = self.figure.add_subplot(grid[1])

    def draw(self):
        true = np.array(SHAPES[self.values['hearing']], dtype=float)
        shortened = self.values['method'] == 'two of three'
        results = [ascending_method(
            simulated_listener(level, self.values['spread'], seed=index),
            shortened=shortened) for index, level in enumerate(true)]
        self.thresholds = np.array([np.nan if result['threshold'] is None
                                    else result['threshold']
                                    for result in results])
        self.average = pure_tone_average(FREQUENCIES, self.thresholds)
        #: Number of tones presented in the whole audiogram.
        self.presentations = sum(len(result['levels'])
                                 for result in results)
        axes = self.audiogramAxes
        axes.clear()
        axes.plot(FREQUENCIES, true, color='0.6', linewidth=4,
                  label='true threshold')
        plot_audiogram(axes, FREQUENCIES, right=self.thresholds)
        axes.set_title('Average of 0.5, 1, 2 and 4 kHz: %.0f dB HL, '
                       'with %d tones' % (self.average, self.presentations),
                       fontsize=9)
        shown = int(np.argmin(np.abs(FREQUENCIES - self.values['track'])))
        result = results[shown]
        self.track = result
        axes = self.trackAxes
        axes.clear()
        order = np.arange(1, len(result['levels']) + 1)
        heard = np.array(result['responses'])
        levels = np.array(result['levels'])
        axes.plot(order, levels, color='0.6', linewidth=0.8)
        axes.plot(order[heard], levels[heard], 'o', color='C2',
                  label='heard')
        axes.plot(order[~heard], levels[~heard], 'x', color='C3',
                  label='not heard')
        axes.axhline(true[shown], color='0.6', linestyle=':')
        axes.set_xlabel('Tone number at %g Hz' % FREQUENCIES[shown])
        axes.set_ylabel('Level [dB HL]')
        axes.legend(loc='upper right', fontsize=8, ncol=2)

    def sound(self):
        levels = np.where(np.isfinite(self.thresholds), self.thresholds,
                          120.)
        taps = hearing_loss_filter(FREQUENCIES, levels, self.playRate)
        return 0.5 * ss.fftconvolve(self.source(self.playRate), taps), \
            self.playRate

