# -*- coding: utf-8 -*-
"""
Adaptive procedures for thresholds: how a listening test chooses the
level of the next trial from the answers so far.

A threshold is a point on the psychometric function, the curve of the
proportion of right answers along the level. An adaptive procedure does
not measure the whole curve: it moves the level towards the point it is
after and spends its trials there. The procedures differ in the point
they converge on, in how fast they get there, and in what they assume.

    * `UpDown`, the transformed staircase of Levitt: down after n right
      answers in a row, up after one wrong. It converges where
      p^n = 0.5: 50 % for 1, 70.7 % for 2, 79.4 % for 3. It assumes
      nothing about the curve, and is the most used;
    * `WeightedUpDown`, of Kaernbach: one step down after each right
      answer and a larger step up after each wrong one, in the ratio
      p / (1 - p), which converges on any proportion p;
    * `StochasticApproximation`, of Robbins and Monro: a step
      proportional to how far the answer was from the target, that
      shrinks as 1 / n. With the acceleration of Kesten it shrinks only
      when the direction changes, so a bad start is left quickly;
    * `Bayesian`, in the manner of QUEST and ZEST: it keeps the
      probability of each possible threshold, updates it after every
      answer with an assumed shape of the curve, and puts the next
      trial at the mean. With the right slope its results spread a
      little less than those of a staircase of the same length (some
      15 % with 30 trials, in the tests here), and it states how sure it
      is;
    * `BrandKollmeier`, for sentence tests scored by words: a step
      proportional to how far the score of the sentence was from the
      target, over the slope of the curve, that shrinks with each
      reversal.

All have the same use: `level` is the level of the next trial, `answer`
takes its result, `finished` says when to stop, and `result` gives the
threshold. `listener` and `run` simulate a test.

References, from which the procedures were written from memory, without
the papers at hand: Levitt (1971), "Transformed up-down methods in
psychoacoustics", JASA 49; Kaernbach (1991), "Simple adaptive testing
with the weighted up-down method", Percept. Psychophys. 49; Robbins and
Monro (1951) and Kesten (1958); Watson and Pelli (1983), "QUEST", and
King-Smith et al. (1994), "ZEST"; Brand and Kollmeier (2002), JASA 111.
The tests check that each one converges on the point it claims.

Available:

    >>> pytta.psychophysics.listener(threshold, slope)
    >>> pytta.psychophysics.UpDown(numDown=2)
    >>> pytta.psychophysics.WeightedUpDown(target=0.75)
    >>> pytta.psychophysics.StochasticApproximation(target=0.5)
    >>> pytta.psychophysics.Bayesian(levels)
    >>> pytta.psychophysics.BrandKollmeier()
    >>> pytta.psychophysics.run(procedure, respond)
    >>> pytta.psychophysics.ProcedurePanel()
"""

import numpy as np

from .edu._demo import Demo


__all__ = ['psychometric', 'level_at', 'listener', 'UpDown',
           'WeightedUpDown', 'StochasticApproximation', 'Bayesian',
           'BrandKollmeier', 'run', 'ProcedurePanel']


def psychometric(level, threshold, slope, guess=0., lapse=0.):
    """
    Logistic psychometric function: the proportion of right answers at
    a level.

    Parameters (default), (type):
    ------------------------------

        * level (), (array-like):
            level of the stimulus;

        * threshold (), (float):
            level of the middle of the curve, half way between the
            guessing rate and its top;

        * slope (), (float):
            slope there for a curve from 0 to 1, in proportion per unit
            of level, e.g. 0.15 per dB;

        * guess (0.), (float):
            proportion right by chance: 0.5 with two alternatives, 0
            for an open answer;

        * lapse (0.), (float):
            proportion of wrong answers far above the threshold;

    Return (type):
    --------------

        * p (ndarray):
            guess + (1 - guess - lapse) / (1 + exp(-4 slope (x - T))).
    """
    core = 1 / (1 + np.exp(-4 * slope * (np.asarray(level, dtype=float)
                                         - threshold)))
    return guess + (1 - guess - lapse) * core


def level_at(proportion, threshold, slope, guess=0., lapse=0.):
    """Level at which `psychometric` has a given proportion of right
    answers: the point that a procedure with that target converges
    on."""
    core = (proportion - guess) / (1 - guess - lapse)
    return threshold - np.log(1 / core - 1) / (4 * slope)


def listener(threshold, slope, guess=0., lapse=0., numItems=1, seed=None):
    """
    A simulated listener: a function of the level that returns the
    proportion of `numItems` items answered right, drawn from
    `psychometric`. With one item it is 0 or 1.
    """
    rng = np.random.default_rng(seed)

    def respond(level):
        return rng.binomial(numItems, psychometric(
            level, threshold, slope, guess, lapse)) / numItems
    return respond


class _Procedure(object):
    numTrials = None

    def __init__(self, start, numTrials):
        self.level = float(start)
        self.numTrials = numTrials
        self.track, self.responses = [], []

    @property
    def finished(self):
        return len(self.track) >= self.numTrials

    def answer(self, response):
        """Give the result of the trial at `level`: True or False, or
        the proportion of its items that were right. The level of the
        next trial is then in `level`."""
        if self.finished:
            raise RuntimeError("The procedure has ended.")
        self.track.append(self.level)
        self.responses.append(float(response))
        self._update(float(response))
        return self.level


class UpDown(_Procedure):
    """
    Transformed up-down staircase.

    Parameters (default), (type):
    ------------------------------

        * numDown (2), (int):
            right answers in a row that take the level down. One wrong
            answer takes it up;

        * start (0.), (float):
            level of the first trial;

        * steps (4., 2.), (tuple):
            size of the step, the first until the second reversal and
            the next after each two reversals, the last one kept;

        * numTrials (40), (int):
            number of trials;

        * discard (2), (int):
            reversals left out of the result, at the start.

    `target` is the proportion that the staircase converges on,
    0.5^(1 / numDown), and `reversals` the levels at which the direction
    changed.
    """

    def __init__(self, numDown=2, start=0., steps=(4., 2.), numTrials=40,
                 discard=2):
        _Procedure.__init__(self, start, numTrials)
        self.numDown, self.steps, self.discard = numDown, steps, discard
        self.target = 0.5**(1 / numDown)
        self.reversals = []
        self._run, self._direction = 0, 0

    def _step(self):
        return self.steps[min(len(self.reversals) // 2, len(self.steps) - 1)]

    def _update(self, response):
        if response >= 0.5:
            self._run += 1
            if self._run < self.numDown:
                return
            direction = -1
        else:
            direction = 1
        self._run = 0
        if self._direction and direction != self._direction:
            self.reversals.append(self.level)
        self._direction = direction
        self.level += direction * self._step()

    def result(self):
        """Mean of the levels of the reversals, without the first
        `discard`, taken in pairs so that ups and downs weigh the same.
        None with fewer than two left."""
        kept = self.reversals[self.discard:]
        kept = kept[len(kept) % 2:]
        return float(np.mean(kept)) if len(kept) >= 2 else None


class WeightedUpDown(_Procedure):
    """
    Weighted up-down staircase: one step down after each right answer
    and a step up of stepDown x target / (1 - target) after each wrong
    one, which balances at the proportion `target`.

    Parameters (default), (type):
    ------------------------------

        * target (0.75), (float):
            proportion of right answers to converge on;

        * start (0.), (float), stepDown (1.), (float):
            first level and step down;

        * numTrials (40), (int), discard (2), (int):
            as in `UpDown`.
    """

    def __init__(self, target=0.75, start=0., stepDown=1., numTrials=40,
                 discard=2):
        _Procedure.__init__(self, start, numTrials)
        self.target, self.stepDown, self.discard = target, stepDown, discard
        self.stepUp = stepDown * target / (1 - target)
        self.reversals = []
        self._direction = 0

    def _update(self, response):
        direction = -1 if response >= 0.5 else 1
        if self._direction and direction != self._direction:
            self.reversals.append(self.level)
        self._direction = direction
        self.level += self.stepUp if direction > 0 else -self.stepDown

    result = UpDown.result


class StochasticApproximation(_Procedure):
    """
    Stochastic approximation: level <- level - (c / n)(z - target), with
    the response z and a counter n.

    Parameters (default), (type):
    ------------------------------

        * target (0.5), (float):
            proportion of right answers to converge on;

        * start (0.), (float):
            first level;

        * c (10.), (float):
            first step for a response at one end, in units of level.
            About 1 / slope of the psychometric function is the best;

        * accelerated (True), (bool):
            True counts n up only when the direction of the step
            changes, after the first two trials (Kesten). False counts
            every trial (Robbins and Monro);

        * numTrials (30), (int):
            number of trials.
    """

    def __init__(self, target=0.5, start=0., c=10., accelerated=True,
                 numTrials=30):
        _Procedure.__init__(self, start, numTrials)
        self.target, self.c, self.accelerated = target, c, accelerated
        self._count, self._direction = 1, 0

    def _update(self, response):
        move = -(response - self.target)
        direction = int(np.sign(move))
        trial = len(self.track)
        if not self.accelerated:
            self._count = trial
        elif trial > 2 and direction and self._direction \
                and direction != self._direction:
            self._count += 1
        elif trial <= 2:
            self._count = trial
        if direction:
            self._direction = direction
        self.level += self.c / self._count * move

    def result(self):
        """The level reached, which is where the next trial would
        be."""
        return float(self.level)


class Bayesian(_Procedure):
    """
    Bayesian procedure: the probability of each candidate threshold is
    updated after every answer, and the next trial goes to the mean.

    Parameters (default), (type):
    ------------------------------

        * levels (), (array-like):
            candidate thresholds, an even grid over the range where the
            threshold may be;

        * slope (0.15), (float), guess (0.), (float), lapse (0.02),
          (float):
            shape assumed for the psychometric function, as in
            `psychometric`. The threshold found is the middle of that
            curve;

        * prior (None), (tuple):
            mean and standard deviation of a Gaussian prior. None takes
            all candidates as equally likely;

        * numTrials (30), (int), numItems (1), (int):
            number of trials, and items scored in each one.
    """

    def __init__(self, levels, slope=0.15, guess=0., lapse=0.02, prior=None,
                 numTrials=30, numItems=1):
        self.levels = np.asarray(levels, dtype=float)
        self.slope, self.guess, self.lapse = slope, guess, lapse
        self.numItems = numItems
        if prior is None:
            self._log = np.zeros(self.levels.size)
        else:
            self._log = -0.5 * ((self.levels - prior[0]) / prior[1])**2
        _Procedure.__init__(self, self._mean(), numTrials)

    def posterior(self):
        """Probability of each candidate threshold."""
        weights = np.exp(self._log - np.max(self._log))
        return weights / np.sum(weights)

    def _mean(self):
        return float(np.sum(self.posterior() * self.levels))

    def _update(self, response):
        p = psychometric(self.track[-1], self.levels, self.slope,
                         self.guess, self.lapse)
        right = response * self.numItems
        self._log += right * np.log(p) + (self.numItems - right) \
            * np.log(1 - p)
        self.level = self._mean()

    def result(self):
        """Mean of the probability of the threshold."""
        return self._mean()

    def deviation(self):
        """Standard deviation of that probability: how sure the
        procedure is."""
        weights = self.posterior()
        return float(np.sqrt(np.sum(weights * (self.levels
                                               - self._mean())**2)))


class BrandKollmeier(_Procedure):
    """
    Procedure for sentence tests scored by words: the level moves by
    -f(i) (score - target) / slope, with f(i) = 1.5 x 1.41^(-i) after i
    reversals, not below 0.1.

    Parameters (default), (type):
    ------------------------------

        * target (0.5), (float):
            proportion of words right to converge on;

        * slope (0.15), (float):
            slope of the psychometric function assumed, per unit of
            level;

        * start (0.), (float), numTrials (20), (int):
            first level and number of sentences;

        * discard (4), (int):
            sentences left out of the result, at the start.
    """

    def __init__(self, target=0.5, slope=0.15, start=0., numTrials=20,
                 discard=4):
        _Procedure.__init__(self, start, numTrials)
        self.target, self.slope, self.discard = target, slope, discard
        self.numReversals, self._direction = 0, 0

    def _update(self, response):
        move = -(response - self.target)
        direction = int(np.sign(move))
        if direction and self._direction and direction != self._direction:
            self.numReversals += 1
        if direction:
            self._direction = direction
        factor = max(1.5 * 1.41**(-self.numReversals), 0.1)
        self.level += factor * move / self.slope

    def result(self):
        """Mean of the levels after the first `discard` sentences, with
        the level that the next one would have. The original uses a
        maximum likelihood fit of the curve to all the sentences."""
        kept = self.track[self.discard:] + [self.level]
        return float(np.mean(kept)) if self.track else None


def run(procedure, respond):
    """
    Run a procedure to its end with a function that answers each
    level, e.g. from `listener`, and return its result.
    """
    while not procedure.finished:
        procedure.answer(respond(procedure.level))
    return procedure.result()


#: Procedures of the panel: how to build each one for a number of
#: trials, and the number of items of each trial.
_PANEL = {
    '1 down, 1 up': (lambda n: UpDown(1, 10., numTrials=n), 1),
    '2 down, 1 up': (lambda n: UpDown(2, 10., numTrials=n), 1),
    '3 down, 1 up': (lambda n: UpDown(3, 10., numTrials=n), 1),
    'weighted, 75 %': (lambda n: WeightedUpDown(0.75, 10., 1.5,
                                                 numTrials=n), 1),
    'stochastic approximation': (lambda n: StochasticApproximation(
        0.5, 10., numTrials=n), 1),
    'Bayesian': (lambda n: Bayesian(np.arange(-30., 30.5, 0.5),
                                    numTrials=n), 1),
    'Brand and Kollmeier': (lambda n: BrandKollmeier(start=10.,
                                                     numTrials=n), 5),
}


class ProcedurePanel(Demo):
    """
    One adaptive procedure with a simulated listener: its track, and
    the results of two hundred such tests against the level that the
    procedure is meant to find. It shows the point each procedure
    converges on, its bias and its spread for a number of trials.
    """

    title = 'Adaptive procedures'
    figureSize = (10.5, 7)
    sliders = (('threshold', 'Middle of the psychometric function', -15.,
                5., -5., 0.5),
               ('slope', 'Slope [%/dB]', 4., 30., 15., 1.),
               ('trials', 'Trials', 10., 80., 40., 2.),
               ('run', 'Run shown', 0., 50., 0., 1.))
    choices = (('procedure', 'Procedure', tuple(_PANEL)),)

    def build(self, area):
        grid = area.subgridspec(1, 2, wspace=0.3, width_ratios=(1.5, 1))
        self.trackAxes = self.figure.add_subplot(grid[0])
        self.resultAxes = self.figure.add_subplot(grid[1])

    def one(self, seed):
        """One test with the settings of the panel; returns the
        procedure after its last trial."""
        make, items = _PANEL[self.values['procedure']]
        procedure = make(int(self.values['trials']))
        run(procedure, listener(self.values['threshold'],
                                self.values['slope'] / 100.,
                                numItems=items, seed=seed))
        return procedure

    def draw(self):
        shown = self.one(int(self.values['run']))
        target = getattr(shown, 'target', 0.5)
        #: Level that the procedure is meant to find.
        self.goal = float(level_at(target, self.values['threshold'],
                                   self.values['slope'] / 100.))
        results = [self.one(seed).result() for seed in range(100, 300)]
        results = np.array([value for value in results if value is not None])
        self.bias = float(np.mean(results) - self.goal)
        self.spread = float(np.std(results))
        axes = self.trackAxes
        axes.clear()
        order = np.arange(1, len(shown.track) + 1)
        right = np.array(shown.responses) >= 0.5
        track = np.array(shown.track)
        axes.plot(order, track, color='0.6', linewidth=0.8)
        axes.plot(order[right], track[right], 'o', color='C2',
                  label='right')
        axes.plot(order[~right], track[~right], 'x', color='C3',
                  label='wrong')
        axes.axhline(self.goal, color='C0', linestyle='--',
                     label='level of %.0f %%' % (100 * target))
        axes.set_xlabel('Trial')
        axes.set_ylabel('Level [dB]')
        axes.legend(loc='upper right', fontsize=8)
        axes = self.resultAxes
        axes.clear()
        axes.hist(results, bins=20, color='C0', alpha=0.8)
        axes.axvline(self.goal, color='C3', linestyle='--')
        axes.set_xlabel('Result of 200 tests [dB]')
        axes.set_ylabel('Tests')
        axes.set_title('bias %+.2f dB, spread %.2f dB' % (self.bias,
                                                         self.spread),
                       fontsize=9)
