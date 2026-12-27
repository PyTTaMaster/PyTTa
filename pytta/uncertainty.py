# -*- coding: utf-8 -*-
"""
Measurement uncertainty by the GUM.

The Guide to the expression of uncertainty in measurement (JCGM 100:2008,
also ISO/IEC Guide 98-3) evaluates the standard uncertainty of each input
of a measurement, combines them through the measurement model
y = f(x1, ..., xN), and expands the result to an interval with a stated
level of confidence. This module has those steps for any model given as a
Python function, so the uncertainty of the microphone, the calibrator, the
repetitions and the room can be carried to a sound power level, a level
difference or a reverberation time:

    * Type A evaluation, from repeated observations (4.2);
    * Type B evaluation, from the limits of a distribution (4.3);
    * the law of propagation of uncertainty, with correlated inputs
      (5.1.2 and 5.2.2), the sensitivity coefficients being found by
      central differences;
    * the effective degrees of freedom by the Welch-Satterthwaite formula
      and the coverage factor from the t-distribution (Annex G);
    * the propagation of distributions by the Monte Carlo method of
      Supplement 1 (JCGM 101:2008), for models that are not close to
      linear over the range of the inputs, as happens with levels in
      decibels of quantities with a large relative uncertainty.

Example, the standardized level difference DnT = L1 - L2 + 10 lg(T / 0.5)
with u(L1) = 0.5 dB, u(L2) = 0.8 dB and u(T) = 0.05 s at T = 1 s:

    >>> def model(L1, L2, T):
    ...     return L1 - L2 + 10 * np.log10(T / 0.5)
    >>> result = pytta.uncertainty.combine(model, [80., 30., 1.],
    ...                                    [0.5, 0.8, 0.05])
    >>> result['y'], result['u']        # 53.01 dB and 0.97 dB

Available functions:

    >>> pytta.uncertainty.type_a(observations)
    >>> pytta.uncertainty.type_b(halfWidth, distribution)
    >>> pytta.uncertainty.combine(model, values, uncertainties, correlation)
    >>> pytta.uncertainty.effective_dof(contributions, dof)
    >>> pytta.uncertainty.coverage_factor(dof, confidence)
    >>> pytta.uncertainty.monte_carlo(model, values, uncertainties)
"""

import numpy as np
from scipy import stats


__all__ = ['type_a', 'type_b', 'combine', 'effective_dof',
           'coverage_factor', 'monte_carlo']

# Divisor that turns the half-width of a distribution into its standard
# deviation.
_DIVISOR = {'rectangular': np.sqrt(3), 'triangular': np.sqrt(6),
            'arcsine': np.sqrt(2)}


def type_a(observations, axis=0):
    """
    Type A evaluation of standard uncertainty (GUM 4.2).

    The best estimate of a quantity observed n times is the arithmetic
    mean, and its standard uncertainty is the experimental standard
    deviation of the mean, s / n^(1/2), with n - 1 degrees of freedom.

    Parameters (default), (type):
    ------------------------------

        * observations (), (array-like):
            independent observations made under the same conditions;

        * axis (0), (int):
            axis of the observations;

    Return (type):
    --------------

        * mean (float | ndarray):
            best estimate;

        * u (float | ndarray):
            standard uncertainty of the mean;

        * dof (int):
            degrees of freedom, n - 1.
    """
    observations = np.asarray(observations, dtype=float)
    n = observations.shape[axis]
    if n < 2:
        raise ValueError("A Type A evaluation needs at least two "
                         "observations.")
    return (np.mean(observations, axis=axis),
            np.std(observations, axis=axis, ddof=1) / np.sqrt(n), n - 1)


def type_b(halfWidth, distribution='rectangular', coverageFactor=2.):
    """
    Type B evaluation of standard uncertainty (GUM 4.3).

    The standard uncertainty of a quantity known to lie within
    plus or minus `halfWidth`:

        * 'rectangular': a / 3^(1/2), any value in the interval being as
          likely as another, e.g. the resolution of an indication or a
          tolerance with nothing else known (4.3.7);
        * 'triangular': a / 6^(1/2), values near the centre being more
          likely (4.3.9);
        * 'arcsine': a / 2^(1/2), the U-shaped distribution of a quantity
          that cycles sinusoidally between the limits (JCGM 101, 6.4.6);
        * 'normal': a / k, for an expanded uncertainty quoted with the
          coverage factor k, e.g. in a calibration certificate (4.3.3).

    Parameters (default), (type):
    ------------------------------

        * halfWidth (), (float | array-like):
            half-width a of the interval, or the expanded uncertainty;

        * distribution ('rectangular'), (str):
            one of the four above;

        * coverageFactor (2.), (float):
            k of the 'normal' case;

    Return (type):
    --------------

        * u (float | ndarray):
            standard uncertainty.
    """
    halfWidth = np.asarray(halfWidth, dtype=float)
    if distribution == 'normal':
        return halfWidth / coverageFactor
    try:
        return halfWidth / _DIVISOR[distribution]
    except KeyError:
        raise ValueError("'distribution' is 'rectangular', 'triangular', "
                         "'arcsine' or 'normal'.") from None


def combine(model, values, uncertainties, correlation=None, step=1e-3):
    """
    Combined standard uncertainty by the law of propagation (GUM 5).

    u_c^2(y) = sum_i sum_j c_i c_j u(x_i) u(x_j) r(x_i, x_j), Equation
    (13), which for uncorrelated inputs is the sum of (c_i u(x_i))^2,
    Equation (10). The sensitivity coefficients c_i are the partial
    derivatives of the model at the estimates, evaluated numerically as
    (f(x_i + h) - f(x_i - h)) / (2 h) with h = step u(x_i), which is the
    difference that GUM 5.1.3, Note 2, suggests, taken over a smaller
    interval.

    The law is a first-order approximation. When the model is far from
    linear within a few u(x_i) of the estimates, use `monte_carlo`.

    Parameters (default), (type):
    ------------------------------

        * model (), (callable):
            f(x1, ..., xN), returning the value of the measurand;

        * values (), (array-like):
            estimates of the N inputs;

        * uncertainties (), (array-like):
            their standard uncertainties;

        * correlation (None), (array-like):
            N by N matrix of correlation coefficients between the
            inputs. None means uncorrelated inputs;

        * step (1e-3), (float):
            size of the difference, as a fraction of each uncertainty;

    Return (type):
    --------------

        * result (dict):

            - 'y': value of the model at the estimates;
            - 'u': combined standard uncertainty u_c(y);
            - 'sensitivity': the coefficients c_i;
            - 'contributions': c_i u(x_i), the uncertainty that each
              input alone brings to y, with its sign.
    """
    values = np.array(values, dtype=float)
    u = np.array(uncertainties, dtype=float)
    if values.ndim != 1 or values.shape != u.shape:
        raise ValueError("'values' and 'uncertainties' must hold one "
                         "number for each input.")
    if np.any(u < 0):
        raise ValueError("A standard uncertainty is not negative.")
    N = values.size
    if correlation is None:
        r = np.eye(N)
    else:
        r = np.asarray(correlation, dtype=float)
        if r.shape != (N, N) or not np.allclose(r, r.T) \
                or not np.allclose(np.diag(r), 1) or np.any(np.abs(r) > 1):
            raise ValueError("'correlation' must be a symmetric N by N "
                             "matrix with ones in the diagonal and values "
                             "from -1 to 1.")
    c = np.zeros(N)
    for i in range(N):
        if u[i] == 0:
            continue
        h = step * u[i]
        up, down = values.copy(), values.copy()
        up[i] += h
        down[i] -= h
        c[i] = (float(model(*up)) - float(model(*down))) / (2 * h)
    contributions = c * u
    variance = contributions @ r @ contributions
    return {'y': float(model(*values)), 'u': float(np.sqrt(max(variance, 0))),
            'sensitivity': c, 'contributions': contributions}


def effective_dof(contributions, dof):
    """
    Effective degrees of freedom of a combined standard uncertainty, by
    the Welch-Satterthwaite formula (GUM G.4.1, Equation G.2b):
    nu_eff = u_c^4 / sum(u_i^4 / nu_i), for uncorrelated inputs.

    Parameters (default), (type):
    ------------------------------

        * contributions (), (array-like):
            u_i(y) = c_i u(x_i) of each input, from `combine`;

        * dof (), (array-like):
            degrees of freedom of each u(x_i): n - 1 for a Type A
            evaluation, and np.inf for a Type B evaluation whose limits
            are taken as exactly known (G.4.3);

    Return (type):
    --------------

        * nu (float):
            effective degrees of freedom, np.inf when every input has
            infinite degrees of freedom.
    """
    ui = np.asarray(contributions, dtype=float)
    nu = np.asarray(dof, dtype=float)
    if ui.shape != nu.shape:
        raise ValueError("One degree of freedom is needed for each "
                         "contribution.")
    denominator = np.sum(ui**4 / nu)
    if denominator == 0:
        return np.inf
    return float(np.sum(ui**2)**2 / denominator)


def coverage_factor(dof=np.inf, confidence=0.9545):
    """
    Coverage factor k_p = t_p(nu) of the expanded uncertainty
    U = k u_c(y) (GUM 6.2.1 and G.3).

    With many degrees of freedom k is 2 for a level of confidence of
    95.45 %, and 1.96 for 95 %. With few it grows: 2.13 for 20 degrees
    of freedom and 2.87 for 4, at 95.45 % (Table G.2). The effective
    degrees of freedom are truncated to the integer below, as G.4.1
    recommends.

    Parameters (default), (type):
    ------------------------------

        * dof (np.inf), (float):
            degrees of freedom, e.g. from `effective_dof`;

        * confidence (0.9545), (float):
            level of confidence p, between 0 and 1;

    Return (type):
    --------------

        * k (float):
            coverage factor.
    """
    if not 0 < confidence < 1:
        raise ValueError("'confidence' is between 0 and 1.")
    if np.isinf(dof):
        return float(stats.norm.ppf(0.5 + confidence / 2))
    if dof < 1:
        raise ValueError("The degrees of freedom are at least 1.")
    return float(stats.t.ppf(0.5 + confidence / 2, np.floor(dof)))


def monte_carlo(model, values, uncertainties, distributions=None,
                numTrials=200000, confidence=0.95, seed=None):
    """
    Propagation of distributions by the Monte Carlo method (JCGM 101).

    Each input is drawn from its distribution, the model is evaluated for
    each draw, and the output is summarized by its mean, its standard
    deviation and the probabilistically symmetric interval that holds the
    stated fraction of the values (JCGM 101, 7.6 and 7.7). The inputs
    are taken as independent.

    Parameters (default), (type):
    ------------------------------

        * model (), (callable):
            f(x1, ..., xN). It is called once with arrays of numTrials
            values when it accepts them, and once per trial otherwise;

        * values (), (array-like):
            estimates of the N inputs, the centre of each distribution;

        * uncertainties (), (array-like):
            their standard uncertainties;

        * distributions (None), (list of str):
            'normal', 'rectangular', 'triangular' or 'arcsine' for each
            input. None means normal for all;

        * numTrials (200000), (int):
            number of draws;

        * confidence (0.95), (float):
            coverage probability of the interval;

        * seed (None), (int):
            seed of the random generator, for a repeatable result;

    Return (type):
    --------------

        * result (dict):

            - 'y': mean of the output;
            - 'u': its standard deviation, the standard uncertainty;
            - 'interval': (low, high), the coverage interval;
            - 'samples': the numTrials values of the output.
    """
    values = np.array(values, dtype=float)
    u = np.array(uncertainties, dtype=float)
    if values.ndim != 1 or values.shape != u.shape:
        raise ValueError("'values' and 'uncertainties' must hold one "
                         "number for each input.")
    if distributions is None:
        distributions = ['normal'] * values.size
    if len(distributions) != values.size:
        raise ValueError("One distribution is needed for each input.")
    rng = np.random.default_rng(seed)
    draws = []
    for value, ui, name in zip(values, u, distributions):
        if name == 'normal':
            draw = rng.normal(value, ui, numTrials)
        elif name == 'rectangular':
            a = ui * np.sqrt(3)
            draw = rng.uniform(value - a, value + a, numTrials)
        elif name == 'triangular':
            a = ui * np.sqrt(6)
            draw = rng.triangular(value - a, value, value + a, numTrials) \
                if a > 0 else np.full(numTrials, value)
        elif name == 'arcsine':
            a = ui * np.sqrt(2)
            draw = value + a * np.sin(rng.uniform(0, 2 * np.pi, numTrials))
        else:
            raise ValueError("A distribution is 'normal', 'rectangular', "
                             "'triangular' or 'arcsine'.")
        draws.append(draw)
    try:
        samples = np.asarray(model(*draws), dtype=float)
        if samples.shape != (numTrials,):
            raise ValueError
    except Exception:
        samples = np.array([float(model(*trial)) for trial in zip(*draws)])
    tail = (1 - confidence) / 2
    low, high = np.quantile(samples, [tail, 1 - tail])
    return {'y': float(np.mean(samples)),
            'u': float(np.std(samples, ddof=1)),
            'interval': (float(low), float(high)), 'samples': samples}
