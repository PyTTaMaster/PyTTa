# -*- coding: utf-8 -*-
"""
Adaptive filters: a filter that adjusts its own coefficients, sample by
sample, to make an error small.

The filter has an input x and a wanted output d. At each sample it gives
y = w . x, with the last samples of x, looks at the error e = d - y and
moves its coefficients w to reduce it. What d is makes the use:

    * system identification: d is the output of an unknown system fed
      with x, and w becomes its impulse response. It is how a room, an
      echo path or the secondary path of a noise control system is
      measured while it is in use;
    * echo and noise cancellation: d is a signal with an unwanted part
      that is correlated with x, and e is the signal without it;
    * active noise control: the filter drives a loudspeaker so that its
      sound cancels a disturbance at a microphone. Between the filter
      and the microphone there is the secondary path (loudspeaker, air,
      microphone), so the plain algorithm does not work; the reference
      is first filtered by an estimate of that path, the filtered-x LMS.

The algorithms:

    * LMS: w <- w + mu e x. Simple, and stable only for a step mu below
      about 2 / (number of coefficients x power of x);
    * NLMS: the step divided by the power of the samples in the filter,
      so that it does not depend on the level of the input;
    * RLS: least squares with a forgetting factor. It converges in
      about twice the number of coefficients whatever the spectrum of
      x, at a cost that grows with the square of that number.

References:

    * S. Haykin, "Adaptive filter theory" (LMS, NLMS, RLS);
    * S. M. Kuo, D. R. Morgan, "Active noise control systems", Wiley,
      1996 (filtered-x LMS).

The algorithms are written here in their textbook form, from memory of
those books, and are checked by the tests against known systems.

Available functions and window:

    >>> pytta.adaptive.lms(x, d, numTaps, mu)
    >>> pytta.adaptive.nlms(x, d, numTaps, mu)
    >>> pytta.adaptive.rls(x, d, numTaps, forgetting)
    >>> pytta.adaptive.fxlms(reference, disturbance, secondaryPath,
    ...                      numTaps, mu)
    >>> pytta.adaptive.AdaptivePanel()
"""

import numpy as np
import scipy.signal as ss

from .edu._demo import Demo


__all__ = ['lms', 'nlms', 'rls', 'fxlms', 'AdaptivePanel']


def _result(y, e, w):
    return {'output': y, 'error': e, 'weights': w}


def _lms(x, d, numTaps, mu, normalized, regularization):
    x = np.asarray(x, dtype=float)
    d = np.asarray(d, dtype=float)
    if x.size != d.size:
        raise ValueError("The two signals must have the same length.")
    w = np.zeros(numTaps)
    line = np.zeros(numTaps)
    y, e = np.zeros(x.size), np.zeros(x.size)
    with np.errstate(over='ignore', invalid='ignore'):
        for n in range(x.size):
            line[1:] = line[:-1]
            line[0] = x[n]
            y[n] = w @ line
            e[n] = d[n] - y[n]
            step = mu / (regularization + line @ line) if normalized else mu
            w = w + step * e[n] * line
    return _result(y, e, w)


def lms(x, d, numTaps, mu):
    """
    Least mean squares filter.

    Parameters (default), (type):
    ------------------------------

        * x (), (array-like):
            input of the filter;

        * d (), (array-like):
            wanted output, of the same length;

        * numTaps (), (int):
            number of coefficients;

        * mu (), (float):
            step. Stable below about 2 / (numTaps x mean square of x);
            a tenth of that is a usual start;

    Return (type):
    --------------

        * result (dict):
            'output', the output y of the filter, 'error', d - y, and
            'weights', the coefficients at the end. With a step that is
            too large they are not finite.
    """
    return _lms(x, d, numTaps, mu, False, 0.)


def nlms(x, d, numTaps, mu=0.5, regularization=1e-8):
    """
    Normalized least mean squares filter: the step of `lms` divided by
    the energy of the samples in the filter.

    Parameters (default), (type):
    ------------------------------

        * x, d, numTaps:
            as in `lms`;

        * mu (0.5), (float):
            step, stable from 0 to 2 whatever the level of the input.
            1 is the fastest, and smaller values leave less error at
            the end when there is noise;

        * regularization (1e-8), (float):
            added to the energy, against a division by zero in silence;

    Return (type):
    --------------

        * result (dict):
            as in `lms`.
    """
    return _lms(x, d, numTaps, mu, True, regularization)


def rls(x, d, numTaps, forgetting=0.999, delta=100.):
    """
    Recursive least squares filter.

    Parameters (default), (type):
    ------------------------------

        * x, d, numTaps:
            as in `lms`;

        * forgetting (0.999), (float):
            weight of the past, from just under 1 down. 1 never
            forgets; 0.99 remembers about 100 samples and follows a
            system that changes;

        * delta (100.), (float):
            start of the inverse correlation matrix, delta times the
            identity. Large when the signal is well above the noise;

    Return (type):
    --------------

        * result (dict):
            as in `lms`, with 'error' as the error before each update.
    """
    x = np.asarray(x, dtype=float)
    d = np.asarray(d, dtype=float)
    if x.size != d.size:
        raise ValueError("The two signals must have the same length.")
    w = np.zeros(numTaps)
    P = delta * np.eye(numTaps)
    line = np.zeros(numTaps)
    y, e = np.zeros(x.size), np.zeros(x.size)
    for n in range(x.size):
        line[1:] = line[:-1]
        line[0] = x[n]
        Px = P @ line
        gain = Px / (forgetting + line @ Px)
        y[n] = w @ line
        e[n] = d[n] - y[n]
        w = w + gain * e[n]
        P = (P - np.outer(gain, Px)) / forgetting
    return _result(y, e, w)


def fxlms(reference, disturbance, secondaryPath, numTaps, mu,
          secondaryEstimate=None):
    """
    Active noise control with the filtered-x LMS algorithm, simulated.

    The control filter takes the reference, a signal correlated with
    the noise, and drives a loudspeaker. Its sound reaches the error
    microphone through the secondary path and adds to the disturbance.
    The coefficients move by mu e x', with x' the reference filtered by
    the estimate of the secondary path.

    Parameters (default), (type):
    ------------------------------

        * reference (), (array-like):
            reference signal;

        * disturbance (), (array-like):
            noise at the error microphone with the control off, of the
            same length;

        * secondaryPath (), (array-like):
            impulse response from the output of the filter to the error
            microphone;

        * numTaps (), (int):
            number of coefficients of the control filter;

        * mu (), (float):
            step, bounded as in `lms` by the power of the filtered
            reference, and lower the longer the delay of the path;

        * secondaryEstimate (None), (array-like):
            estimate of the secondary path that the algorithm uses.
            None takes the path itself. The algorithm stays stable
            while the phase of the estimate is within 90 degrees of the
            true one;

    Return (type):
    --------------

        * result (dict):
            'error', the signal at the error microphone with the
            control on; 'output', the signal sent to the loudspeaker;
            'weights', the control filter at the end; 'reduction', the
            level of the disturbance over that of the error in the
            last tenth of the signals, in dB.
    """
    x = np.asarray(reference, dtype=float)
    d = np.asarray(disturbance, dtype=float)
    if x.size != d.size:
        raise ValueError("The two signals must have the same length.")
    path = np.asarray(secondaryPath, dtype=float)
    estimate = path if secondaryEstimate is None \
        else np.asarray(secondaryEstimate, dtype=float)
    filtered = ss.lfilter(estimate, 1., x)
    w = np.zeros(numTaps)
    line, filteredLine = np.zeros(numTaps), np.zeros(numTaps)
    sent = np.zeros(path.size)
    y, e = np.zeros(x.size), np.zeros(x.size)
    with np.errstate(over='ignore', invalid='ignore'):
        for n in range(x.size):
            line[1:] = line[:-1]
            line[0] = x[n]
            filteredLine[1:] = filteredLine[:-1]
            filteredLine[0] = filtered[n]
            y[n] = w @ line
            sent[1:] = sent[:-1]
            sent[0] = y[n]
            e[n] = d[n] + path @ sent
            w = w - mu * e[n] * filteredLine
        last = slice(-max(x.size // 10, 1), None)
        reduction = 10 * np.log10(np.mean(d[last]**2) / np.mean(e[last]**2))
    return {'error': e, 'output': y, 'weights': w,
            'reduction': float(reduction)}


class AdaptivePanel(Demo):
    """
    An adaptive filter learning an unknown system from noise: the error
    along time for the algorithm chosen, and the impulse response found
    over the true one. With 'coloured' input, LMS and NLMS slow down
    and RLS does not.
    """

    title = 'Adaptive filters'
    figureSize = (10.5, 7)
    sliders = (('step', 'Step of LMS and NLMS (relative)', 0.02, 1.5, 0.3,
                0.02),
               ('noise', 'Noise at the output [dB]', -80., -10., -40., 5.),
               ('taps', 'Coefficients', 8., 64., 32., 4.))
    choices = (('algorithm', 'Algorithm', ('NLMS', 'LMS', 'RLS')),
               ('input', 'Input', ('white', 'coloured')))
    numSamples = 3000

    def build(self, area):
        grid = area.subgridspec(2, 1, hspace=0.38)
        self.errorAxes = self.figure.add_subplot(grid[0])
        self.responseAxes = self.figure.add_subplot(grid[1])

    def system(self):
        """The unknown system of the panel, 24 samples long."""
        n = np.arange(24)
        return np.exp(-n / 6.) * np.cos(0.9 * n)

    def draw(self):
        rng = np.random.default_rng(0)
        x = rng.standard_normal(self.numSamples)
        if self.values['input'] == 'coloured':
            x = ss.lfilter([1.], [1., -0.9], x)
            x /= np.std(x)
        true = self.system()
        d = ss.lfilter(true, 1., x) + 10**(self.values['noise'] / 20) \
            * rng.standard_normal(x.size)
        taps = int(self.values['taps'])
        kind = self.values['algorithm']
        if kind == 'LMS':
            # The step is given as a fraction of the stability bound.
            result = lms(x, d, taps, self.values['step'] / (taps * np.var(x)))
        elif kind == 'NLMS':
            result = nlms(x, d, taps, self.values['step'])
        else:
            result = rls(x, d, taps)
        self.result = result
        error = np.convolve(result['error']**2, np.ones(50) / 50, 'same')
        with np.errstate(divide='ignore', invalid='ignore'):
            level = 10 * np.log10(error)
        self.finalError = float(np.nanmean(level[-300:]))
        axes = self.errorAxes
        axes.clear()
        axes.plot(level, color='C3')
        axes.set_ylim(-90, 10)
        axes.set_xlabel('Sample')
        axes.set_ylabel('Error [dB]')
        axes = self.responseAxes
        axes.clear()
        axes.stem(np.arange(true.size), true, linefmt='0.6', markerfmt='o',
                  basefmt='0.8', label='true system')
        axes.plot(np.arange(taps), result['weights'], 'C0x',
                  label='adaptive filter')
        axes.set_xlabel('Coefficient')
        axes.set_ylabel('Value')
        axes.legend(loc='upper right', fontsize=8)
