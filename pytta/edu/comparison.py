# -*- coding: utf-8 -*-
"""
Listening tests that compare sounds: ABX and MUSHRA.

    * ABX asks whether two sounds can be told apart. In each trial the
      listener hears A, B and X, which is one of the two, and says which.
      The result is the number of correct answers and the probability of
      getting that many or more by guessing, from the binomial
      distribution;
    * MUSHRA (ITU-R BS.1534) asks how good several versions of a sound
      are. In each trial the listener compares all the versions with the
      reference and rates each one from 0 to 100. Among them, unknown to
      the listener, are the reference itself and a low-pass filtered
      anchor, which show whether the listener can be relied on. The
      result is the mean and the 95 % confidence interval of each
      version.

The windows apply the tests with buttons and sliders, and the classes
under them hold the logic, so that a test can be scripted or simulated.

The text of ITU-R BS.1534 was not at hand. The cut-off of the anchor,
3.5 kHz, and the rule for setting listeners aside, a rating of the hidden
reference below 90 in more than 15 % of the trials, are the ones usually
quoted from that Recommendation and are arguments here: they should be
checked against it before a test is reported as following it.

Available classes and functions:

    >>> pytta.edu.comparison.abx_p_value(numCorrect, numTrials)
    >>> pytta.edu.comparison.ABXSession(numTrials)
    >>> pytta.edu.comparison.ABXTest(a, b, samplingRate)
    >>> pytta.edu.comparison.lowpass_anchor(signal, samplingRate)
    >>> pytta.edu.comparison.MushraSession(conditions, numTrials)
    >>> pytta.edu.comparison.MushraTest(reference, conditions, samplingRate)
    >>> pytta.edu.comparison.mushra_statistics(scores)
    >>> pytta.edu.comparison.mushra_screen(scores, referenceIndex)
"""

import numpy as np
import scipy.signal as ss
from scipy import stats


__all__ = ['abx_p_value', 'ABXSession', 'ABXTest', 'lowpass_anchor',
           'MushraSession', 'MushraTest', 'mushra_statistics',
           'mushra_screen']


def _sound(signal):
    if hasattr(signal, 'timeSignal'):
        signal = signal.timeSignal
    return np.squeeze(np.asarray(signal, dtype=float))


def abx_p_value(numCorrect, numTrials):
    """
    Probability of `numCorrect` or more correct answers in `numTrials`
    trials by guessing: the upper tail of the binomial distribution with
    a chance of one half. 12 of 16 gives 0.038, the usual example of a
    result below 5 %.
    """
    if not 0 <= numCorrect <= numTrials:
        raise ValueError("The correct answers are between 0 and the number "
                         "of trials.")
    return float(stats.binom.sf(numCorrect - 1, numTrials, 0.5))


class ABXSession(object):
    """
    Logic of an ABX test.

    Parameters (default), (type):
    ------------------------------

        * numTrials (16), (int):
            number of trials;

        * seed (None), (int):
            seed of the choice of X in each trial.

    Attributes:
    ------------

        * trial: number of the present trial, from 0;
        * x: 'A' or 'B', what X is in the present trial. A window does
          not show it;
        * answers: True or False for each trial answered;
        * finished: True after the last trial.
    """

    def __init__(self, numTrials=16, seed=None):
        self.numTrials = int(numTrials)
        rng = np.random.default_rng(seed)
        self._xs = ['AB'[k] for k in rng.integers(2, size=self.numTrials)]
        self.answers = []

    @property
    def trial(self):
        return len(self.answers)

    @property
    def finished(self):
        return self.trial >= self.numTrials

    @property
    def x(self):
        return None if self.finished else self._xs[self.trial]

    def answer(self, choice):
        """Say that X is 'A' or 'B'. Returns True when that is right."""
        if self.finished:
            raise RuntimeError("The test has ended.")
        if choice not in ('A', 'B'):
            raise ValueError("The answer is 'A' or 'B'.")
        correct = choice == self.x
        self.answers.append(correct)
        return correct

    def result(self):
        """
        The dict of the test so far: 'numCorrect', 'numTrials' and
        'pValue', the probability of that score by guessing.
        """
        numCorrect = int(np.sum(self.answers))
        return {'numCorrect': numCorrect, 'numTrials': self.trial,
                'pValue': abx_p_value(numCorrect, self.trial)
                if self.trial else 1.}


class ABXTest(object):
    """
    Window that applies an ABX test.

    The buttons play A, B and X, and two more give the answer. The score
    is shown only at the end, so that it does not guide the listener.

    Parameters (default), (type):
    ------------------------------

        * a, b (), (SignalObj | ndarray):
            the two sounds, aligned in time and matched in level;

        * samplingRate (44100), (int):
            sampling rate of the sounds, in Hz;

        * numTrials (16), (int):
            number of trials;

        * seed (None), (int):
            seed of the choice of X;

        * show (True), (bool):
            open the window. False is for scripts and tests, where the
            test is driven with `respond`.
    """

    def __init__(self, a, b, samplingRate=44100, numTrials=16, seed=None,
                 show=True):
        import matplotlib.pyplot as plt
        from matplotlib.widgets import Button

        self.sounds = {'A': _sound(a), 'B': _sound(b)}
        self.samplingRate = int(samplingRate)
        self.session = ABXSession(numTrials, seed)
        self.figure = plt.figure(figsize=(7, 3.2))
        grid = self.figure.add_gridspec(2, 6, left=0.05, right=0.95,
                                        top=0.75, bottom=0.1, hspace=0.4)
        self._text = self.figure.text(0.5, 0.88, '', ha='center',
                                      fontsize=11)
        self._buttons = []
        layout = (('Play A', grid[0, 0:2], lambda: self.play('A')),
                  ('Play B', grid[0, 2:4], lambda: self.play('B')),
                  ('Play X', grid[0, 4:6], lambda: self.play('X')),
                  ('X is A', grid[1, 0:3], lambda: self.respond('A')),
                  ('X is B', grid[1, 3:6], lambda: self.respond('B')))
        for label, cell, action in layout:
            button = Button(self.figure.add_subplot(cell), label)
            button.on_clicked(lambda event, action=action: action())
            self._buttons.append(button)
        self._write()
        if show:
            plt.show(block=False)

    def play(self, which):
        """Play 'A', 'B' or 'X' on the default output device."""
        import sounddevice
        if which == 'X':
            which = self.session.x
        if which is not None:
            sounddevice.play(self.sounds[which], self.samplingRate)

    def respond(self, choice):
        """Answer the present trial with 'A' or 'B'."""
        if self.session.finished:
            return None
        correct = self.session.answer(choice)
        self._write()
        return correct

    def result(self):
        """The dict of `ABXSession.result`."""
        return self.session.result()

    def _write(self):
        if self.session.finished:
            result = self.result()
            self._text.set_text(
                '%d of %d correct. By guessing, that or more happens with '
                'a probability of %.3f.' % (result['numCorrect'],
                                            result['numTrials'],
                                            result['pValue']))
        else:
            self._text.set_text('Trial %d of %d' % (self.session.trial + 1,
                                                    self.session.numTrials))
        self.figure.canvas.draw_idle()

    def close(self):
        """Close the window."""
        import matplotlib.pyplot as plt
        plt.close(self.figure)


def lowpass_anchor(signal, samplingRate, cutoff=3500.):
    """
    Low-pass filtered version of a sound, to serve as the anchor of a
    MUSHRA test: a version that is clearly worse, which ties the low end
    of the scale. An eighth-order Butterworth filter run forwards and
    backwards, so that it adds no delay.
    """
    sos = ss.butter(8, cutoff, fs=samplingRate, output='sos')
    return ss.sosfiltfilt(sos, _sound(signal), axis=0)


class MushraSession(object):
    """
    Logic of a MUSHRA test: the order of the versions in each trial,
    hidden from the listener, and the ratings.

    Parameters (default), (type):
    ------------------------------

        * conditions (), (list of str):
            names of the versions under test. 'reference' and 'anchor'
            are added to them as the hidden reference and the anchor;

        * numTrials (1), (int):
            number of trials, e.g. one for each excerpt;

        * seed (None), (int):
            seed of the order.

    Attributes:
    ------------

        * conditions: all the versions, with the hidden reference and
          the anchor;
        * order: for each trial, the version at each position that the
          listener sees;
        * ratings: array (trials, positions) with the ratings given, nan
          where none was.
    """

    def __init__(self, conditions, numTrials=1, seed=None):
        self.conditions = ['reference', 'anchor'] + [
            name for name in conditions if name not in ('reference',
                                                        'anchor')]
        rng = np.random.default_rng(seed)
        self.order = [list(rng.permutation(self.conditions))
                      for _ in range(int(numTrials))]
        self.ratings = np.full((int(numTrials), len(self.conditions)),
                               np.nan)

    def rate(self, trial, position, score):
        """Give the version at a position of a trial a rating from 0 to
        100."""
        if not 0 <= score <= 100:
            raise ValueError("A rating goes from 0 to 100.")
        self.ratings[trial, position] = float(score)

    def complete(self, trial):
        """
        Whether a trial can be closed: every version is rated, and at
        least one has 100, since one of them is the reference.
        """
        row = self.ratings[trial]
        return bool(np.all(np.isfinite(row)) and np.max(row) == 100)

    def scores(self):
        """
        The ratings by version: array (trials, conditions) in the order
        of `conditions`, the hidden reference first and the anchor
        second.
        """
        table = np.full(self.ratings.shape, np.nan)
        for trial, order in enumerate(self.order):
            for position, name in enumerate(order):
                table[trial, self.conditions.index(name)] = \
                    self.ratings[trial, position]
        return table


def mushra_statistics(scores, confidence=0.95):
    """
    Mean and confidence interval of each version of a MUSHRA test.

    Parameters (default), (type):
    ------------------------------

        * scores (), (array-like):
            ratings with the versions in the last axis, e.g. (listeners,
            trials, conditions) or (trials, conditions). Every rating of
            a version counts as one observation;

        * confidence (0.95), (float):
            level of confidence of the interval;

    Return (type):
    --------------

        * mean (ndarray):
            mean rating of each version;

        * halfWidth (ndarray):
            half-width of the confidence interval, t s / n^(1/2), with
            the t-distribution for n - 1 degrees of freedom.
    """
    scores = np.asarray(scores, dtype=float)
    flat = scores.reshape(-1, scores.shape[-1])
    count = np.sum(np.isfinite(flat), axis=0)
    mean = np.nanmean(flat, axis=0)
    with np.errstate(invalid='ignore', divide='ignore'):
        deviation = np.nanstd(flat, axis=0, ddof=1)
        halfWidth = stats.t.ppf(0.5 + confidence / 2, count - 1) \
            * deviation / np.sqrt(count)
    return mean, halfWidth


def mushra_screen(scores, referenceIndex=0, lowest=90., fraction=0.15):
    """
    Listeners to set aside after a MUSHRA test: those who rated the
    hidden reference below `lowest` in more than `fraction` of the
    trials, and so did not find it.

    Parameters (default), (type):
    ------------------------------

        * scores (), (array-like):
            ratings (listeners, trials, conditions);

        * referenceIndex (0), (int):
            position of the hidden reference among the conditions;

        * lowest (90.), (float):
            rating below which the reference counts as missed;

        * fraction (0.15), (float):
            largest fraction of missed trials that is accepted;

    Return (type):
    --------------

        * rejected (ndarray of bool):
            True for each listener to set aside.
    """
    scores = np.asarray(scores, dtype=float)
    if scores.ndim != 3:
        raise ValueError("'scores' is (listeners, trials, conditions).")
    missed = scores[:, :, referenceIndex] < lowest
    return np.mean(missed, axis=1) > fraction


class MushraTest(object):
    """
    Window that applies a MUSHRA test.

    Each trial shows a button for the reference and, for each version in
    an order hidden from the listener, a button to play it and a slider
    from 0 to 100. 'Next' closes the trial once every version is rated
    and one of them has 100.

    Parameters (default), (type):
    ------------------------------

        * reference (), (SignalObj | ndarray, or a list of them):
            the reference, or one for each trial;

        * conditions (), (dict):
            the versions under test, by name: a sound, or a list with
            one for each trial;

        * samplingRate (44100), (int):
            sampling rate of the sounds, in Hz;

        * anchorCutoff (3500.), (float):
            cut-off of the low-pass anchor made from the reference, in
            Hz;

        * seed (None), (int):
            seed of the order;

        * show (True), (bool):
            open the window. False is for scripts and tests, where the
            test is driven with `rate` and `next`.
    """

    def __init__(self, reference, conditions, samplingRate=44100,
                 anchorCutoff=3500., seed=None, show=True):
        import matplotlib.pyplot as plt
        from matplotlib.widgets import Button, Slider

        references = reference if isinstance(reference, (list, tuple)) \
            else [reference]
        self.samplingRate = int(samplingRate)
        self.numTrials = len(references)
        self._sounds = []
        for trial, item in enumerate(references):
            clean = _sound(item)
            sounds = {'reference': clean,
                      'anchor': lowpass_anchor(clean, samplingRate,
                                               anchorCutoff)}
            for name, versions in conditions.items():
                version = versions[trial] if isinstance(
                    versions, (list, tuple)) else versions
                sounds[name] = _sound(version)
            self._sounds.append(sounds)
        self.session = MushraSession(list(conditions), self.numTrials, seed)
        self.trial = 0
        numPositions = len(self.session.conditions)

        self.figure = plt.figure(figsize=(1.3 * numPositions + 3, 5.5))
        grid = self.figure.add_gridspec(
            2, numPositions + 2, height_ratios=(1, 0.12), left=0.05,
            right=0.97, top=0.88, bottom=0.05, hspace=0.25, wspace=0.6)
        self._text = self.figure.text(0.5, 0.94, '', ha='center',
                                      fontsize=11)
        self._referenceButton = Button(self.figure.add_subplot(grid[1, 0]),
                                       'Reference')
        self._referenceButton.on_clicked(lambda event:
                                         self.play('reference'))
        self._sliders, self._buttons = [], []
        for position in range(numPositions):
            slider = Slider(self.figure.add_subplot(grid[0, position + 1]),
                            '%d' % (position + 1), 0, 100, valinit=0,
                            valstep=1, orientation='vertical')
            slider.on_changed(lambda value, position=position:
                              self.session.rate(self.trial, position,
                                                value))
            self._sliders.append(slider)
            button = Button(self.figure.add_subplot(grid[1, position + 1]),
                            'Play')
            button.on_clicked(lambda event, position=position:
                              self.play(position))
            self._buttons.append(button)
        self._nextButton = Button(
            self.figure.add_subplot(grid[1, numPositions + 1]), 'Next')
        self._nextButton.on_clicked(lambda event: self.next())
        self._write()
        if show:
            plt.show(block=False)

    @property
    def finished(self):
        return self.trial >= self.numTrials

    def play(self, which):
        """Play 'reference', or the version at a position of the present
        trial, on the default output device."""
        import sounddevice
        if self.finished:
            return
        name = which if which == 'reference' \
            else self.session.order[self.trial][which]
        sounddevice.play(self._sounds[self.trial][name], self.samplingRate)

    def rate(self, position, score):
        """Give the version at a position of the present trial a rating
        from 0 to 100. The slider follows."""
        self.session.rate(self.trial, position, score)
        slider = self._sliders[position]
        slider.eventson = False
        slider.set_val(score)
        slider.eventson = True

    def next(self):
        """
        Close the present trial. Returns False, and stays, while a
        version is not rated or none has 100.
        """
        if self.finished or not self.session.complete(self.trial):
            self._text.set_text('Rate every version, and give 100 to the '
                                'one that is the reference.')
            self.figure.canvas.draw_idle()
            return False
        self.trial += 1
        for slider in self._sliders:
            slider.eventson = False
            slider.set_val(0)
            slider.eventson = True
        self._write()
        return True

    def result(self):
        """
        The dict of the test: 'conditions', the names with the hidden
        reference and the anchor first; 'scores', (trials, conditions);
        'mean' and 'halfWidth', from `mushra_statistics`.
        """
        scores = self.session.scores()
        mean, halfWidth = mushra_statistics(scores)
        return {'conditions': list(self.session.conditions),
                'scores': scores, 'mean': mean, 'halfWidth': halfWidth}

    def _write(self):
        if self.finished:
            result = self.result()
            self._text.set_text('   '.join(
                '%s %.0f' % (name, mean) for name, mean
                in zip(result['conditions'], result['mean'])))
        else:
            self._text.set_text('Trial %d of %d: compare each version with '
                                'the reference' % (self.trial + 1,
                                                   self.numTrials))
        self.figure.canvas.draw_idle()

    def close(self):
        """Close the window."""
        import matplotlib.pyplot as plt
        plt.close(self.figure)
