# -*- coding: utf-8 -*-
"""
Damping of a structural mode from a measured frequency response or decay.

The loss factor eta of a mode is the fraction of its vibration energy lost
per radian. It is 1 / Q, and twice the damping ratio. Three ways to get it
from a measurement are given here:

    * the half-power bandwidth: the width of the resonance peak 3 dB below
      its top, over the resonance frequency. It is the quickest, and it is
      biased when other modes or the mass and stiffness of the rest of the
      structure add to the response near the peak;
    * the decay: a band that rings with a reverberation time T60 at the
      frequency f has eta = ln(10^6) / (2 pi f T60) = 2.2 / (f T60). It is
      the method for plates and panels with many modes in each band;
    * the circle fit (Kennedy and Pancu, 1947): near a resonance the
      response of a mode draws a circle in the complex plane, and what
      the other modes add moves and turns the circle without changing
      it. Fitting the circle and the way the points run along it gives
      the natural frequency and the loss factor free of that bias.

The formulas are derived in the docstrings from the response of one mode
with hysteretic damping, alpha(w) = A / (w_r^2 - w^2 + j eta w_r^2), for
which the circle is exact in the receptance (displacement over force). For
a mobility (velocity over force) and light damping the three methods hold
as approximations.

Reference:

    * D. J. Ewins, "Modal testing: theory, practice and application",
      2nd ed., Research Studies Press, 2000.

Available functions:

    >>> pytta.damping.half_power(frequencies, magnitude)
    >>> pytta.damping.loss_factor_from_decay(frequency, T60)
    >>> pytta.damping.decay_time(frequency, lossFactor)
    >>> pytta.damping.circle_fit(frequencies, frf)
"""

import numpy as np


__all__ = ['half_power', 'loss_factor_from_decay', 'decay_time',
           'circle_fit']


def _crossing(x, y, level, start, step):
    # Walks from `start` in the direction of `step` until y falls below
    # `level`, and interpolates the abscissa of the crossing.
    k = start
    while 0 <= k + step < y.size and y[k + step] >= level:
        k += step
    if not 0 <= k + step < y.size:
        raise ValueError("The response does not fall far enough on one "
                         "side of the peak within the frequencies given.")
    return x[k] + (level - y[k]) / (y[k + step] - y[k]) * (x[k + step] - x[k])


def half_power(frequencies, magnitude, drop=3.0103):
    """
    Resonance frequency and loss factor from the width of a peak.

    The peak is the highest value of the magnitude, and the two
    frequencies where the level is `drop` dB below it are interpolated.
    For one mode, the width between the points n dB down is
    eta f0 (10^(n/10) - 1)^(1/2), so
    eta = (f2 - f1) / (f0 (10^(n/10) - 1)^(1/2)), which for 3.01 dB is
    the usual (f2 - f1) / f0. The resonance frequency is taken as the
    middle of the two points.

    Parameters (default), (type):
    ------------------------------

        * frequencies (), (array-like):
            frequencies around one resonance peak, in Hz, in rising
            order and fine enough to have several points inside the
            width of the peak;

        * magnitude (), (array-like):
            magnitude of the frequency response at those frequencies,
            linear;

        * drop (3.0103), (float):
            level below the peak where the width is taken, in dB. A
            larger one uses more of the peak, and a smaller one is less
            disturbed by neighbouring modes;

    Return (type):
    --------------

        * f0 (float):
            resonance frequency, in Hz;

        * eta (float):
            loss factor.
    """
    f = np.asarray(frequencies, dtype=float)
    level = 20 * np.log10(np.abs(np.asarray(magnitude, dtype=float)))
    if f.ndim != 1 or f.shape != level.shape:
        raise ValueError("One magnitude is needed for each frequency.")
    peak = int(np.argmax(level))
    target = level[peak] - drop
    f1 = _crossing(f, level, target, peak, -1)
    f2 = _crossing(f, level, target, peak, +1)
    f0 = (f1 + f2) / 2
    return float(f0), float((f2 - f1) / (f0 * np.sqrt(10**(drop / 10) - 1)))


def loss_factor_from_decay(frequency, T60):
    """
    Loss factor from the reverberation time of a structure:
    eta = ln(10^6) / (2 pi f T60), about 2.2 / (f T60), with the centre
    frequency of the band in Hz and the time for the vibration level to
    fall 60 dB in seconds.
    """
    return np.log(1e6) / (2 * np.pi * np.asarray(frequency, dtype=float)
                          * np.asarray(T60, dtype=float))


def decay_time(frequency, lossFactor):
    """
    Reverberation time of a structure from its loss factor, in seconds:
    T60 = ln(10^6) / (2 pi f eta), the inverse of
    `loss_factor_from_decay`.
    """
    return np.log(1e6) / (2 * np.pi * np.asarray(frequency, dtype=float)
                          * np.asarray(lossFactor, dtype=float))


def circle_fit(frequencies, frf):
    """
    Natural frequency, loss factor and modal constant of one mode by the
    circle fit.

    Near the resonance the receptance of a mode with hysteretic damping,
    alpha = A / (w_r^2 - w^2 + j eta w_r^2), runs along a circle, and a
    constant added by the other modes only moves the circle. The steps:

        1. a circle is fitted to the points by least squares;
        2. the angle phi of each point is taken around the centre of the
           circle. Along the circle tan((phi - phi_r) / 2) =
           (w_r^2 - w^2) / (eta w_r^2), a straight line in w^2, where
           phi_r is the angle at the resonance;
        3. phi_r is found as the angle where phi changes fastest with
           w^2, the line is fitted to the points within a quarter of a
           turn to each side of it, and its two coefficients give w_r
           and eta;
        4. the diameter that ends at the resonance gives the modal
           constant, A = j eta w_r^2 2 (alpha_r - centre).

    Parameters (default), (type):
    ------------------------------

        * frequencies (), (array-like):
            frequencies around one resonance, in Hz, in rising order,
            covering the peak to a few bandwidths on each side;

        * frf (), (array-like):
            complex frequency response at those frequencies;

    Return (type):
    --------------

        * result (dict):

            - 'f0': natural frequency, in Hz;
            - 'eta': loss factor;
            - 'modalConstant': A, complex, in the unit of the response
              times (rad/s)^2;
            - 'centre', 'radius': the fitted circle;
            - 'residual': rms distance of the points from the circle,
              as a fraction of the radius, which tells how well one mode
              describes the data.
    """
    f = np.asarray(frequencies, dtype=float)
    H = np.asarray(frf, dtype=complex)
    if f.ndim != 1 or f.shape != H.shape or f.size < 6:
        raise ValueError("At least six points are needed, one response "
                         "for each frequency.")
    # 1. Algebraic least squares circle: x^2 + y^2 + a x + b y + c = 0.
    x, y = H.real, H.imag
    a, b, c = np.linalg.lstsq(np.stack([x, y, np.ones(f.size)], axis=1),
                              -(x**2 + y**2), rcond=None)[0]
    centre = complex(-a / 2, -b / 2)
    radius = float(np.sqrt(abs(centre)**2 - c))
    residual = float(np.sqrt(np.mean((np.abs(H - centre) - radius)**2))
                     / radius)
    # 2. Angle around the centre, and its rate of change with w^2.
    w2 = (2 * np.pi * f)**2
    phi = np.unwrap(np.angle(H - centre))
    rate = np.abs(np.gradient(phi, w2))
    fastest = int(np.argmax(rate))
    phiR = phi[fastest]
    # 3. Straight line of tan((phi - phi_r) / 2) over w^2, on the half
    #    of the circle around the resonance.
    near = np.abs(phi - phiR) < np.pi / 2
    if np.count_nonzero(near) < 3:
        raise ValueError("Too few points around the resonance: the "
                         "frequencies are too coarse for this mode.")
    slope, intercept = np.polyfit(w2[near], np.tan((phi[near] - phiR) / 2),
                                  1)
    wr2 = -intercept / slope
    # The line crosses zero at w_r^2. Its slope is 1 / (eta w_r^2) in
    # size, with the sign of the direction in which the points run.
    eta = 1 / (abs(slope) * wr2)
    # 4. The resonance point, on the circle at the angle of w_r^2.
    phiAtResonance = np.interp(wr2, w2, phi)
    resonance = centre + radius * np.exp(1j * phiAtResonance)
    modal = 1j * eta * wr2 * 2 * (resonance - centre)
    return {'f0': float(np.sqrt(wr2) / (2 * np.pi)), 'eta': float(eta),
            'modalConstant': complex(modal), 'centre': centre,
            'radius': radius, 'residual': residual}
