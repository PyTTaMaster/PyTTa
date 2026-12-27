# -*- coding: utf-8 -*-
"""
Listening experiments for a course of psychoacoustics.

The student measures a threshold of his or her own hearing with the method
used in the laboratory, and leaves with the track of the experiment and
the psychometric function:

    * `Staircase`: the transformed up-down procedure of Levitt (1971). The
      level of the stimulus goes down after a number of correct answers in
      a row and up after one wrong answer, and so settles where the
      listener is right 70.7 % of the time (2 down, 1 up) or 79.4 %
      (3 down, 1 up). The threshold is the mean of the last reversals;
    * stimuli for three classic tasks in two intervals: which tone is
      higher (frequency discrimination), which is louder (level
      discrimination) and which noise has a tone in it (masking);
    * `StaircaseTest`: the window that plays each trial, takes the answer
      with a button and draws the track;
    * `psychometric_fit`: a logistic function fitted by maximum likelihood
      to the proportion of correct answers at each level;
    * two demonstrations to hear: the pitch of a tone whose fundamental is
      missing, and the precedence effect, in which a sound and its echo
      are heard as one, at the side of the first.

These are tools for teaching. An experiment for research also needs
calibrated headphones, a quiet room and the checks of a proper protocol.

Reference:

    * H. Levitt, "Transformed up-down methods in psychoacoustics",
      J. Acoust. Soc. Am. 49 (2), 467-477, 1971.

Available classes and functions:

    >>> pytta.edu.listening.Staircase(start, steps, down)
    >>> pytta.edu.listening.simulated_listener(threshold, slope)
    >>> pytta.edu.listening.psychometric(x, threshold, slope, chance)
    >>> pytta.edu.listening.psychometric_fit(levels, correct, trials)
    >>> pytta.edu.listening.trial(task, level, targetFirst)
    >>> pytta.edu.listening.StaircaseTest(task)
    >>> pytta.edu.listening.MissingFundamentalDemo()
    >>> pytta.edu.listening.PrecedenceDemo()
"""

import numpy as np
from scipy import optimize

from ._demo import Demo


__all__ = ['Staircase', 'simulated_listener', 'psychometric',
           'psychometric_fit', 'trial', 'TASKS', 'StaircaseTest',
           'MissingFundamentalDemo', 'PrecedenceDemo']

_FS = 44100

#: The tasks of `trial`: what `level` means, a start, the steps, and the
#: question put to the listener.
TASKS = {
    'frequency': {'unit': 'difference in frequency [%]', 'start': 4.,
                  'steps': (0.5, 0.25), 'factor': True,
                  'question': 'Which tone was higher?'},
    'level': {'unit': 'difference in level [dB]', 'start': 4.,
              'steps': (1., 0.25), 'factor': False,
              'question': 'Which tone was louder?'},
    'masking': {'unit': 'level of the tone re the noise [dB]', 'start': 0.,
                'steps': (4., 2.), 'factor': False,
                'question': 'Which noise had a tone in it?'},
}


class Staircase(object):
    """
    Transformed up-down procedure.

    Parameters (default), (type):
    ------------------------------

        * start (), (float):
            level of the first trial, easy for the listener;

        * steps ((4., 2.)), (tuple):
            size of the step before and after the first two reversals.
            A larger first step reaches the region of the threshold
            sooner;

        * down (2), (int):
            correct answers in a row that lower the level: 2 for the
            70.7 % point and 3 for the 79.4 % point;

        * numReversals (8), (int):
            reversals after which the run ends;

        * factor (False), (bool):
            True changes the level by a factor, level x 2^(-step) and
            level x 2^(step), for quantities such as a difference in
            frequency that cannot go below zero. False adds and
            subtracts the step;

        * lowest, highest (None), (float):
            limits of the level.

    Attributes:
    ------------

        * level: level of the next trial;
        * levels, answers: the level and the answer of every trial;
        * reversals: the levels at which the direction changed;
        * finished: True after `numReversals` reversals.
    """

    def __init__(self, start, steps=(4., 2.), down=2, numReversals=8,
                 factor=False, lowest=None, highest=None):
        self.level = float(start)
        self.steps = tuple(float(step) for step in steps)
        self.down, self.numReversals = int(down), int(numReversals)
        self.factor = bool(factor)
        self.lowest, self.highest = lowest, highest
        self.levels, self.answers, self.reversals = [], [], []
        self._inARow, self._direction = 0, 0

    @property
    def finished(self):
        return len(self.reversals) >= self.numReversals

    def _move(self, direction):
        if self._direction and direction != self._direction:
            self.reversals.append(self.level)
        self._direction = direction
        step = self.steps[0] if len(self.reversals) < 2 else self.steps[-1]
        if self.factor:
            self.level *= 2.**(direction * step)
        else:
            self.level += direction * step
        if self.lowest is not None:
            self.level = max(self.level, self.lowest)
        if self.highest is not None:
            self.level = min(self.level, self.highest)

    def answer(self, correct):
        """
        Record the answer to the trial at the present level and set the
        level of the next one. Returns that level.
        """
        if self.finished:
            raise RuntimeError("The run has ended.")
        self.levels.append(self.level)
        self.answers.append(bool(correct))
        if correct:
            self._inARow += 1
            if self._inARow == self.down:
                self._inARow = 0
                self._move(-1)
        else:
            self._inARow = 0
            self._move(+1)
        return self.level

    def threshold(self, numLast=6):
        """
        Mean of the levels of the last `numLast` reversals, a geometric
        mean when the steps are factors. nan before there are that many.
        """
        if len(self.reversals) < numLast:
            return np.nan
        last = np.array(self.reversals[-numLast:])
        if self.factor:
            return float(np.exp(np.mean(np.log(last))))
        return float(np.mean(last))


def psychometric(x, threshold, slope, chance=0.5):
    """
    Logistic psychometric function: the probability of a correct answer
    at the level x, chance + (1 - chance) / (1 + exp(-slope (x -
    threshold))). At `threshold` it is half-way between chance and 1,
    75 % in a task with two intervals.
    """
    x = np.asarray(x, dtype=float)
    return chance + (1 - chance) / (1 + np.exp(-slope * (x - threshold)))


def simulated_listener(threshold, slope=1., chance=0.5, seed=None):
    """
    A listener that answers by a psychometric function, to try an
    experiment before it is run with people.

    Returns a function that takes a level and returns True for a correct
    answer, with the probability of `psychometric`.
    """
    rng = np.random.default_rng(seed)

    def listener(level):
        return bool(rng.random() < psychometric(level, threshold, slope,
                                                chance))
    return listener


def psychometric_fit(levels, numCorrect, numTrials, chance=0.5):
    """
    Fit the logistic psychometric function to the answers at each level,
    by maximum likelihood.

    Parameters (default), (type):
    ------------------------------

        * levels (), (array-like):
            levels that were presented;

        * numCorrect (), (array-like):
            correct answers at each level;

        * numTrials (), (array-like):
            trials at each level;

        * chance (0.5), (float):
            probability of a correct answer by guessing: 1 over the
            number of intervals;

    Return (type):
    --------------

        * threshold (float):
            level of the point half-way between chance and 1;

        * slope (float):
            slope parameter, in units of 1 over the unit of the level.
    """
    x = np.asarray(levels, dtype=float)
    k = np.asarray(numCorrect, dtype=float)
    n = np.asarray(numTrials, dtype=float)
    if not x.shape == k.shape == n.shape or x.size < 2:
        raise ValueError("One count of correct answers and of trials is "
                         "needed for each level, at least two levels.")
    spread = np.ptp(x) or 1.

    def cost(parameters):
        p = np.clip(psychometric(x, parameters[0], np.exp(parameters[1]),
                                 chance), 1e-9, 1 - 1e-9)
        return -np.sum(k * np.log(p) + (n - k) * np.log(1 - p))

    best = None
    for slope in (0.5, 2., 8.):
        result = optimize.minimize(cost, [np.mean(x),
                                          np.log(slope * 4 / spread)],
                                   method='Nelder-Mead')
        if best is None or result.fun < best.fun:
            best = result
    return float(best.x[0]), float(np.exp(best.x[1]))


def _tone(frequency, duration=0.3, level=0., samplingRate=_FS):
    time = np.arange(int(duration * samplingRate)) / samplingRate
    ramp = np.minimum(1., np.minimum(time, duration - time) / 0.02)
    return 0.1 * 10**(level / 20) * np.sin(2 * np.pi * frequency * time) \
        * np.sin(0.5 * np.pi * ramp)**2


def trial(task, level, targetFirst, seed=None, samplingRate=_FS):
    """
    The two intervals of a trial, with a silence between them.

    Parameters (default), (type):
    ------------------------------

        * task (), (str):
            'frequency': two tones around 1 kHz, one of them `level`
            percent higher; 'level': two tones of 1 kHz, one of them
            `level` dB louder; 'masking': two bursts of white noise, one
            of them with a tone of 1 kHz at `level` dB re the rms value
            of the noise;

        * level (), (float):
            size of the difference, in the unit of the task;

        * targetFirst (), (bool):
            True puts the higher tone, the louder tone or the tone in
            noise in the first interval;

        * seed (None), (int):
            seed of the noise and of the roving of the frequency;

        * samplingRate (44100), (int):
            sampling rate, in Hz;

    Return (type):
    --------------

        * signal (ndarray):
            the trial, one channel.
    """
    rng = np.random.default_rng(seed)
    if task == 'frequency':
        # The pair moves up and down from trial to trial, so that the
        # listener cannot learn one of the two tones.
        base = 1000. * 2**rng.uniform(-0.1, 0.1)
        target = _tone(base * (1 + level / 100), samplingRate=samplingRate)
        other = _tone(base, samplingRate=samplingRate)
    elif task == 'level':
        target = _tone(1000., level=level, samplingRate=samplingRate)
        other = _tone(1000., samplingRate=samplingRate)
    elif task == 'masking':
        numSamples = int(0.3 * samplingRate)
        noises = 0.05 * rng.standard_normal((2, numSamples))
        other = noises[0]
        target = noises[1] + _tone(1000., samplingRate=samplingRate) \
            * 0.05 / (0.1 / np.sqrt(2)) * 10**(level / 20)
    else:
        raise ValueError("'task' is one of %s." % sorted(TASKS))
    gap = np.zeros(int(0.4 * samplingRate))
    pair = (target, other) if targetFirst else (other, target)
    return np.r_[pair[0], gap, pair[1]]


class StaircaseTest(object):
    """
    Window that runs an adaptive threshold measurement.

    Each trial has two intervals. The button 'Play' plays the trial, and
    the buttons 'First' and 'Second' take the answer. The track is drawn
    as the run goes on, and at the end the threshold is the mean of the
    last six reversals.

    Parameters (default), (type):
    ------------------------------

        * task ('frequency'), (str):
            'frequency', 'level' or 'masking', as in `trial`;

        * down (2), (int):
            correct answers in a row that make the task harder;

        * numReversals (8), (int):
            reversals of the run;

        * seed (None), (int):
            seed of the order of the intervals and of the stimuli;

        * show (True), (bool):
            open the window. False is for scripts and tests, where the
            run is driven with `respond` or `run`.

    Attributes:
    ------------

        * staircase: the `Staircase` of the run;
        * targetFirst: where the target of the present trial is.
    """

    def __init__(self, task='frequency', down=2, numReversals=8, seed=None,
                 show=True):
        import matplotlib.pyplot as plt
        from matplotlib.widgets import Button

        if task not in TASKS:
            raise ValueError("'task' is one of %s." % sorted(TASKS))
        self.task, settings = task, TASKS[task]
        self._rng = np.random.default_rng(seed)
        self.staircase = Staircase(
            settings['start'], settings['steps'], down, numReversals,
            settings['factor'],
            lowest=None if settings['factor'] or task == 'masking' else 0.)
        self._new_trial()

        self.figure = plt.figure(figsize=(8, 5.5))
        grid = self.figure.add_gridspec(2, 3, height_ratios=(1, 0.14),
                                        left=0.11, right=0.97, top=0.9,
                                        bottom=0.05, hspace=0.3)
        self.axes = self.figure.add_subplot(grid[0, :])
        self.axes.set_xlabel('Trial')
        self.axes.set_ylabel(settings['unit'])
        if settings['factor']:
            self.axes.set_yscale('log')
        self._track, = self.axes.plot([], [], '-', color='0.6')
        self._right, = self.axes.plot([], [], 'o', color='tab:green',
                                      label='correct')
        self._wrong, = self.axes.plot([], [], 'x', color='tab:red',
                                      label='wrong')
        self.axes.legend(loc='upper right', fontsize=8)
        self.axes.set_title(settings['question'], fontsize=10)
        self._buttons = []
        for column, (label, action) in enumerate((
                ('Play', self.play), ('First', lambda: self.respond(1)),
                ('Second', lambda: self.respond(2)))):
            button = Button(self.figure.add_subplot(grid[1, column]), label)
            button.on_clicked(lambda event, action=action: action())
            self._buttons.append(button)
        if show:
            plt.show(block=False)

    def _new_trial(self):
        self.targetFirst = bool(self._rng.integers(2))
        self._seed = int(self._rng.integers(2**31))

    def stimulus(self):
        """The two intervals of the present trial, one channel."""
        return trial(self.task, self.staircase.level, self.targetFirst,
                     self._seed)

    def play(self):
        """Play the present trial on the default output device."""
        import sounddevice
        sounddevice.play(self.stimulus(), _FS)

    def respond(self, interval):
        """
        Give the answer to the present trial, 1 or 2 for the interval
        chosen. Returns True when it was correct.
        """
        if self.staircase.finished:
            return None
        correct = (interval == 1) == self.targetFirst
        self.staircase.answer(correct)
        self._new_trial()
        self._redraw()
        return correct

    def run(self, listener):
        """
        Run to the end with a function that takes the level and returns
        True for a correct answer, e.g. `simulated_listener`. Returns
        the threshold.
        """
        while not self.staircase.finished:
            correct = listener(self.staircase.level)
            self.respond(1 if correct == self.targetFirst else 2)
        return self.threshold

    @property
    def threshold(self):
        """Mean of the last six reversals, nan before the run has
        them."""
        return self.staircase.threshold()

    def _redraw(self):
        levels = np.array(self.staircase.levels)
        answers = np.array(self.staircase.answers)
        number = np.arange(1, levels.size + 1)
        self._track.set_data(number, levels)
        self._right.set_data(number[answers], levels[answers])
        self._wrong.set_data(number[~answers], levels[~answers])
        self.axes.relim()
        self.axes.autoscale_view()
        if self.staircase.finished:
            self.axes.set_title('Threshold: %.3g (%s)'
                                % (self.threshold, TASKS[self.task]['unit']),
                                fontsize=10)
        self.figure.canvas.draw_idle()

    def close(self):
        """Close the window."""
        import matplotlib.pyplot as plt
        plt.close(self.figure)


class MissingFundamentalDemo(Demo):
    """
    A tone made of harmonics keeps its pitch when the fundamental is
    taken out: the ear finds the pitch in the spacing of the harmonics.
    """

    title = 'The missing fundamental'
    sliders = (('fundamental', 'Fundamental [Hz]', 80., 400., 200., 5.),
               ('lowest', 'Lowest harmonic present', 1., 6., 1., 1.))

    def build(self, area):
        self.axes = self.figure.add_subplot(area)
        self.axes.set_xlabel('Frequency [Hz]')
        self.axes.set_ylabel('Amplitude')
        self.axes.set_xlim(0, 4000)
        self.axes.set_ylim(0, 1.2)

    @property
    def harmonics(self):
        """Frequencies of the harmonics present, in Hz."""
        return self.values['fundamental'] * np.arange(
            int(self.values['lowest']), int(self.values['lowest']) + 8)

    def draw(self):
        for artist in list(self.axes.collections) + list(self.axes.lines):
            artist.remove()
        self.axes.vlines(self.harmonics, 0, 1, color='tab:blue')
        self.axes.axvline(self.values['fundamental'], color='tab:red',
                          linestyle=':')
        self.axes.set_title('harmonics %d to %d of %g Hz: the pitch stays '
                            'at %g Hz' % (self.values['lowest'],
                                          self.values['lowest'] + 7,
                                          self.values['fundamental'],
                                          self.values['fundamental']),
                            fontsize=9)

    def sound(self):
        time = np.arange(_FS) / _FS
        return 0.1 * sum(np.sin(2 * np.pi * f * time)
                         for f in self.harmonics), _FS


class PrecedenceDemo(Demo):
    """
    A click on the left and its copy on the right, a little later. Up to
    about a millisecond the image moves to the side of the first; from
    there to some tens of milliseconds it stays at the first and the
    second is not heard as a separate sound; later it is heard as an
    echo. Needs headphones or two loudspeakers.
    """

    title = 'Precedence effect'
    sliders = (('delay', 'Delay of the right channel [ms]', 0., 80., 5.,
                0.5),
               ('level', 'Level of the right channel [dB]', -10., 10., 0.,
                1.))

    def build(self, area):
        self.axes = self.figure.add_subplot(area)
        self.axes.set_xlabel('Time [ms]')
        self.axes.set_xlim(-5, 90)
        self.axes.set_ylim(-0.2, 3.5)
        self.axes.set_yticks([0, 2])
        self.axes.set_yticklabels(['right', 'left'])

    @property
    def region(self):
        """What is usually heard at this delay."""
        delay = self.values['delay']
        if delay < 1:
            return 'summing localization: one image between the two'
        if delay < 40:
            return 'precedence: one image, at the first sound'
        return 'echo: two sounds'

    def draw(self):
        for artist in list(self.axes.collections):
            artist.remove()
        gain = 10**(self.values['level'] / 20)
        self.axes.vlines([0], 2, 3, color='tab:blue')
        self.axes.vlines([self.values['delay']], 0, gain, color='tab:orange')
        self.axes.set_title(self.region, fontsize=9)

    def sound(self):
        rng = np.random.default_rng(0)
        burst = rng.standard_normal(int(0.004 * _FS)) \
            * np.hanning(int(0.004 * _FS))
        period = int(0.6 * _FS)
        left = np.zeros(4 * period)
        right = np.zeros(4 * period)
        shift = int(round(self.values['delay'] * 1e-3 * _FS))
        gain = 10**(self.values['level'] / 20)
        for k in range(4):
            start = k * period + int(0.05 * _FS)
            left[start:start + burst.size] += burst
            right[start + shift:start + shift + burst.size] += gain * burst
        return 0.5 * np.stack([left, right], axis=1), _FS
