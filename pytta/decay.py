# -*- coding: utf-8 -*-
"""
Sound energy decays with more than one slope.

In coupled rooms, and in rooms with uneven absorption, the energy decay curve
is a sum of exponential decays, and the reverberation time of a single
straight line fitted to it depends on the range that is fitted. This module
fits the decay model of Xiang et al. (2011) to a Schroeder curve and chooses
the number of slopes.

The model follows from the backward integration, up to the time t_K, of an
energy response made of S exponential decays over a steady background noise:

    H(t) = A_0 (t_K - t)
           + sum_j A_j [exp(-c t / T_j) - exp(-c t_K / T_j)],  j = 1 ... S

with c = 6 ln(10), about 13.8, so that each term falls 60 dB in its decay
time T_j. It has 2 S + 1 parameters: the decay times T_j, the amplitudes
A_j, and the noise term A_0.

What is done here and what is not:

    * the parameters are found by least squares on the level of the curve
      in dB, which is the maximum likelihood estimate for Gaussian errors
      of the same size, in dB, along the curve;
    * the number of slopes is the one with the lowest Bayesian information
      criterion (Schwarz, 1978), BIC = K ln(RSS / K) + (2 S + 1) ln(K),
      the criterion that Xiang et al. (2011) propose for this choice;
    * Xiang et al. explore the posterior of the parameters with sampling,
      which also gives the uncertainty of each one. That is not done here,
      so this is a fit of their model and not their Bayesian analysis;
    * the criterion takes the points of the curve as independent, and the
      points of a Schroeder curve are not. `fit_decay_model` therefore
      reduces the curve to 50 points, and `multislope` only accepts
      slopes that can be told apart. In 20 simulated responses of decaying
      white noise with one slope, and 20 with two, the number of slopes
      came out one too high in 1 of each 20 with 50 points, and in 2 of
      each 20 with 100. A slope found in one measurement should therefore
      be confirmed in others before it is reported.

References:

    * N. Xiang, P. Goggans, T. Jasa, P. Robinson, "Bayesian characterization
      of multiple-slope sound energy decays in coupled-volume systems",
      J. Acoust. Soc. Am. 129 (2), 741-752, 2011.
    * M. R. Schroeder, "New method of measuring reverberation time",
      J. Acoust. Soc. Am. 37, 409-412, 1965.
    * G. Schwarz, "Estimating the dimension of a model", Ann. Stat. 6 (2),
      461-464, 1978.

Available functions:

    >>> pytta.decay.schroeder_curve(ir)
    >>> pytta.decay.decay_model(time, T, A, noise)
    >>> pytta.decay.fit_decay_model(time, curve, numSlopes)
    >>> pytta.decay.multislope(time, curve, maxSlopes)
"""

import itertools

import numpy as np
from scipy import optimize


__all__ = ['schroeder_curve', 'decay_model', 'fit_decay_model',
           'multislope']

_C = 6 * np.log(10)


def schroeder_curve(ir, samplingRate=None):
    """
    Backward integration of the squared impulse response (Schroeder, 1965).

    The integration runs over the whole response and nothing is truncated
    or compensated, because the decay model has a term for the background
    noise.

    Parameters (default), (type):
    ------------------------------

        * ir (), (SignalObj | ImpulsiveResponse | ndarray):
            impulse response, already filtered in the band of interest. An
            array holds one response, or one per column;

        * samplingRate (None), (int):
            sampling rate of an array. Not used with a PyTTa object;

    Return (type):
    --------------

        * time (ndarray):
            time of each sample, in seconds;

        * curve (ndarray):
            decay curve of each channel, (numSamples, numChannels), with
            the value 1 at the start.
    """
    if hasattr(ir, 'systemSignal'):
        ir = ir.systemSignal
    if hasattr(ir, 'timeSignal'):
        samplingRate = ir.samplingRate
        ir = ir.timeSignal
    if samplingRate is None:
        raise ValueError("An array needs its 'samplingRate'.")
    energy = np.array(ir, dtype=float, ndmin=2)
    if energy.shape[0] == 1:
        energy = energy.T
    energy = energy**2
    curve = np.cumsum(energy[::-1], axis=0)[::-1]
    time = np.arange(curve.shape[0]) / samplingRate
    return time, curve / curve[0]


def _basis(time, T):
    tK = time[-1]
    columns = [np.exp(-_C * time / Tj) - np.exp(-_C * tK / Tj) for Tj in T]
    columns.append(tK - time)
    return np.stack(columns, axis=1)


def decay_model(time, T, A, noise=0.0):
    """
    Schroeder curve of a sum of exponential decays over a steady noise.

    Parameters (default), (type):
    ------------------------------

        * time (), (ndarray):
            time of each point, in seconds. The last one is the upper
            limit of the integration, t_K;

        * T (), (float | array-like):
            decay time of each slope, in seconds;

        * A (), (float | array-like):
            amplitude of each slope;

        * noise (0.0), (float):
            noise term A_0, the mean square of the noise in the unit of
            the curve per second.

    Return (type):
    --------------

        * curve (ndarray):
            the model at each time.
    """
    time = np.asarray(time, dtype=float)
    T, A = np.atleast_1d(T).astype(float), np.atleast_1d(A).astype(float)
    if T.shape != A.shape:
        raise ValueError("'T' and 'A' must have one value for each slope.")
    return _basis(time, T) @ np.append(A, noise)


def _reduce(time, curve, numPoints):
    time = np.asarray(time, dtype=float).ravel()
    curve = np.asarray(curve, dtype=float).ravel()
    if time.shape != curve.shape:
        raise ValueError("'time' and 'curve' must have the same length.")
    if numPoints and time.size > numPoints:
        index = np.unique(np.round(np.linspace(0, time.size - 1,
                                               numPoints)).astype(int))
        time, curve = time[index], curve[index]
    return time, curve


def _project(logT, time, curve):
    coefs, residual = optimize.nnls(_basis(time, np.exp(logT)), curve)
    return residual**2, coefs


def _linear_start(t, d, numSlopes, low, high):
    # Decay times on a grid, amplitudes by non-negative least squares on
    # the linear curve: the best combinations start the search in dB.
    grid = np.linspace(low, high, 3 * numSlopes + 5)[1:-1]
    starts = []
    for logT in itertools.combinations(grid, numSlopes):
        rss, coefs = _project(np.array(logT), t, d)
        starts.append((rss, logT, coefs))
    starts.sort(key=lambda start: start[0])
    return starts[:4]


def fit_decay_model(time, curve, numSlopes=1, numPoints=50):
    """
    Fit the decay model with a given number of slopes to a Schroeder curve.

    The squared difference between the levels of the model and of the
    curve, in dB, is minimised over the decay times, the amplitudes and
    the noise term. The decay times are kept between a hundredth of the
    length of the curve and twice that length.

    Parameters (default), (type):
    ------------------------------

        * time (), (ndarray):
            time of each point of the curve, in seconds;

        * curve (), (ndarray):
            Schroeder curve of one channel, in linear units, e.g. from
            `schroeder_curve`;

        * numSlopes (1), (int):
            number of exponential decays, S;

        * numPoints (50), (int):
            the curve is reduced to this number of points, evenly spaced
            in time, before the fit. None keeps every point. A Schroeder
            curve is an integral, so its neighbouring samples are not
            independent, and the criterion that chooses the number of
            slopes counts every point as independent: with more points
            it accepts slopes that are not there;

    Return (type):
    --------------

        * fit (dict):

            - 'T': decay times in seconds, from the shortest;
            - 'A': amplitude of each slope, in the unit of the curve;
            - 'noise': the noise term A_0;
            - 'numSlopes': S;
            - 'rms': root mean square of the residuals, in dB;
            - 'bic': K ln(rss / K) + (2 S + 1) ln(K), where rss is the
              sum of the squared residuals and the lowest value points to
              the model to prefer;
            - 'numPoints': K, the number of fitted points.
    """
    numSlopes = int(numSlopes)
    if numSlopes < 1:
        raise ValueError("'numSlopes' must be at least 1.")
    t, d = _reduce(time, curve, numPoints)
    # The model is zero at the upper limit of the integration, which has
    # no level in dB, and so is a curve that reached zero before it.
    tK = t[-1]
    keep = (d > 0) & (t < tK)
    t, d = t[keep], d[keep]
    K = t.size
    if K < 2 * numSlopes + 2:
        raise ValueError("The curve has too few points for this model.")
    level = 10 * np.log10(d)
    span = tK - t[0]
    low, high = np.log(span / 100), np.log(span * 2)
    floor = np.log(d.max()) - 46  # 200 dB below the top of the curve

    def basis(T):
        columns = [np.exp(-_C * t / Tj) - np.exp(-_C * tK / Tj) for Tj in T]
        columns.append(tK - t)
        return np.stack(columns, axis=1)

    def residuals(x):
        model = basis(np.exp(x[:numSlopes])) @ np.exp(x[numSlopes:])
        return 10 * np.log10(model) - level

    lower = np.r_[np.full(numSlopes, low), np.full(numSlopes + 1, floor)]
    upper = np.r_[np.full(numSlopes, high),
                  np.full(numSlopes + 1, np.log(d.max()) + 5)]
    best = None
    for _, logT, coefs in _linear_start(np.append(t, tK), np.append(d, 0),
                                        numSlopes, low, high):
        start = np.r_[logT, np.log(np.maximum(coefs, np.exp(floor + 23)))]
        result = optimize.least_squares(
            residuals, np.clip(start, lower, upper), bounds=(lower, upper),
            x_scale='jac', max_nfev=200 * (2 * numSlopes + 1))
        if best is None or result.cost < best.cost:
            best = result
    T, A = np.exp(best.x[:numSlopes]), np.exp(best.x[numSlopes:-1])
    order = np.argsort(T)
    # A fit of exact data leaves residuals at the rounding level, where
    # the criterion would compare noise: 1e-6 dB is taken as the floor.
    rss = max(2 * best.cost, K * 1e-12)
    return {'T': T[order], 'A': A[order], 'noise': np.exp(best.x[-1]),
            'numSlopes': numSlopes, 'rms': np.sqrt(rss / K),
            'bic': K * np.log(rss / K) + (2 * numSlopes + 1) * np.log(K),
            'numPoints': K}


def multislope(time, curve, maxSlopes=3, numPoints=50, minRatio=1.5):
    """
    Fit the decay model with 1 to `maxSlopes` slopes and keep the one with
    the lowest Bayesian information criterion.

    A model is a candidate only when its slopes can be told apart: each
    decay time is at least `minRatio` times the one before it, and none
    sits at a limit of the search (see `fit_decay_model`). A slope that
    the fit pushed to a limit, or on top of another, does not describe
    the curve.

    Parameters (default), (type):
    ------------------------------

        * time, curve, numPoints:
            as in `fit_decay_model`;

        * maxSlopes (3), (int):
            largest number of slopes to try;

        * minRatio (1.5), (float):
            smallest ratio between two decay times of a model;

    Return (type):
    --------------

        * fit (dict):
            the dict of `fit_decay_model` for the chosen model, with the
            key 'candidates' added: the list of the fits of every number
            of slopes that was tried.
    """
    time = np.asarray(time, dtype=float).ravel()
    span = time[-1] - time[0]
    candidates = [fit_decay_model(time, curve, S, numPoints)
                  for S in range(1, int(maxSlopes) + 1)]

    def distinct(fit):
        T = fit['T']
        return (np.all(T[1:] >= minRatio * T[:-1])
                and T[0] > 1.01 * span / 100 and T[-1] < 0.99 * span * 2)

    usable = [fit for fit in candidates if distinct(fit)]
    chosen = dict(min(usable or candidates[:1], key=lambda fit: fit['bic']))
    chosen['candidates'] = candidates
    return chosen
