# -*- coding: utf-8 -*-
"""
Experimental modal analysis: natural frequencies, damping ratios and
mode shapes of a structure from measured frequency response functions.

A structure struck with a hammer, or driven by a shaker, and measured at
several points gives one frequency response function (FRF) for each
point. Near each resonance the structure moves as a single degree of
freedom, and the receptance (displacement over force) is the sum of its
modes,

    H(w) = sum of A_r / (w_r^2 - w^2 + 2 j zeta_r w_r w)

with the natural frequency w_r, the damping ratio zeta_r and the modal
constant A_r of each mode, which is the product of the mode shape at the
point of the force and at the point of the response.

    * `peak_picking` reads each mode from the magnitude: the frequency
      of the peak, and the damping from the width of the peak 3 dB
      below its top. It is quick, and biased when the modes are close
      or the frequency resolution is coarse;
    * `sdof_fit` fits the expression of one mode, with a constant for
      the other modes, to the complex FRF around a peak by least
      squares. It uses all the points of the band and is the better
      estimate;
    * `mode_shapes` takes the shape of each mode from the imaginary
      part of the FRFs of all the points at its natural frequency;
    * `mac` compares two shapes: 1 for the same shape, 0 for
      orthogonal ones.

For FRFs of velocity or acceleration over force, divide by j w or by
-w^2 first, or pass `kind`.

Reference: D. J. Ewins, "Modal testing: theory, practice and
application". The expressions are the usual ones of that book, written
from memory and checked by the tests on structures of known modes.

Available functions and window:

    >>> pytta.modal.frf_from_modes(frequency, naturalFrequencies,
    ...                            dampingRatios, modalConstants)
    >>> pytta.modal.to_receptance(frequency, H, kind)
    >>> pytta.modal.peak_picking(frequency, H)
    >>> pytta.modal.sdof_fit(frequency, H, band)
    >>> pytta.modal.mode_shapes(frequency, H, naturalFrequencies)
    >>> pytta.modal.mac(shape1, shape2)
    >>> pytta.modal.ModalPanel()
"""

import numpy as np
import scipy.signal as ss
from scipy.optimize import minimize

from .edu._demo import Demo


__all__ = ['frf_from_modes', 'to_receptance', 'peak_picking', 'sdof_fit',
           'mode_shapes', 'mac', 'ModalPanel']


def frf_from_modes(frequency, naturalFrequencies, dampingRatios,
                   modalConstants):
    """
    Receptance of a structure from its modes, with viscous damping.

    Parameters (default), (type):
    ------------------------------

        * frequency (), (array-like):
            frequencies, in Hz;

        * naturalFrequencies (), (array-like):
            natural frequency of each mode, in Hz;

        * dampingRatios (), (array-like):
            damping ratio of each mode, e.g. 0.01 for 1 %;

        * modalConstants (), (array-like):
            modal constant of each mode, in 1/kg for mass-normalized
            shapes: (modes,), or (modes, points) for the FRFs of
            several points at once;

    Return (type):
    --------------

        * H (ndarray):
            complex receptance, in m/N: (frequencies,) or
            (frequencies, points).
    """
    w = 2 * np.pi * np.asarray(frequency, dtype=float)
    wr = 2 * np.pi * np.atleast_1d(np.asarray(naturalFrequencies,
                                              dtype=float))
    zeta = np.atleast_1d(np.asarray(dampingRatios, dtype=float))
    A = np.asarray(modalConstants, dtype=float)
    single = A.ndim == 1
    A = A[:, None] if single else A
    denominator = wr[None, :]**2 - w[:, None]**2 \
        + 2j * zeta[None, :] * wr[None, :] * w[:, None]
    H = (1 / denominator) @ A
    return H[:, 0] if single else H


def to_receptance(frequency, H, kind='accelerance'):
    """
    Receptance (displacement over force) from a mobility (velocity over
    force) or an accelerance (acceleration over force), by dividing by
    j w or by -w^2. The value at zero frequency is set to nan.
    """
    w = 2 * np.pi * np.asarray(frequency, dtype=float)
    H = np.asarray(H, dtype=complex)
    shape = (-1,) + (1,) * (H.ndim - 1)
    if kind == 'receptance':
        return H
    if kind == 'mobility':
        divisor = 1j * w
    elif kind == 'accelerance':
        divisor = -w**2
    else:
        raise ValueError("'kind' is 'receptance', 'mobility' or "
                         "'accelerance'.")
    with np.errstate(divide='ignore', invalid='ignore'):
        return np.where(divisor.reshape(shape) == 0, np.nan,
                        H / divisor.reshape(shape))


def peak_picking(frequency, H, prominence=6., floor=50.):
    """
    Modes read from the peaks of the magnitude of one FRF.

    Parameters (default), (type):
    ------------------------------

        * frequency (), (array-like):
            frequencies, in Hz, evenly spaced;

        * H (), (array-like):
            complex receptance at those frequencies;

        * prominence (6.), (float):
            how far a peak has to stand above its surroundings to count
            as a mode, in dB;

        * floor (50.), (float):
            peaks more than this many dB below the highest one are
            left out, as noise;

    Return (type):
    --------------

        * modes (list of dict):
            for each peak, 'frequency' in Hz; 'damping', the damping
            ratio from the half-power bandwidth, (f2 - f1) / (2 fn), or
            nan when the peak does not fall 3 dB on both sides; and
            'constant', the magnitude of the modal constant,
            |H| 2 zeta w_n^2.
    """
    frequency = np.asarray(frequency, dtype=float)
    magnitude = np.abs(np.asarray(H))
    level = 20 * np.log10(np.maximum(magnitude, 1e-300))
    peaks, _ = ss.find_peaks(level, prominence=prominence,
                             height=np.max(level) - floor)
    modes = []
    for peak in peaks:
        half = magnitude[peak] / np.sqrt(2)
        left = peak
        while left > 0 and magnitude[left] > half:
            left -= 1
        right = peak
        while right < magnitude.size - 1 and magnitude[right] > half:
            right += 1
        damping = np.nan
        if magnitude[left] <= half and magnitude[right] <= half:
            # Linear interpolation of the two half-power frequencies.
            f1 = np.interp(half, magnitude[left:left + 2],
                           frequency[left:left + 2])
            f2 = np.interp(half, magnitude[right - 1:right + 1][::-1],
                           frequency[right - 1:right + 1][::-1])
            damping = (f2 - f1) / (2 * frequency[peak])
        modes.append({'frequency': float(frequency[peak]),
                      'damping': float(damping),
                      'constant': float(magnitude[peak] * 2 * damping
                                        * (2 * np.pi * frequency[peak])**2)})
    return modes


def sdof_fit(frequency, H, band):
    """
    One mode fitted to the complex FRF inside a frequency band, by
    least squares: a linear solution first, and then a search for the
    frequency and the damping that leave the smallest error.

    The model is H(w) = A / (w_r^2 - w^2 + 2 j zeta w_r w) + R, with a
    complex constant R for what the other modes add in the band.

    Parameters (default), (type):
    ------------------------------

        * frequency (), (array-like):
            frequencies, in Hz;

        * H (), (array-like):
            complex receptance at those frequencies;

        * band (), (tuple):
            lower and upper frequencies of the fit, in Hz, around one
            peak: a few bandwidths of the peak to each side, and narrow
            enough for the other modes to be nearly constant in it;

    Return (type):
    --------------

        * mode (dict):
            'frequency' in Hz, 'damping' (ratio), 'constant' (complex
            modal constant A) and 'residual' (R).
    """
    frequency = np.asarray(frequency, dtype=float)
    H = np.asarray(H, dtype=complex)
    inside = (frequency >= band[0]) & (frequency <= band[1])
    if np.count_nonzero(inside) < 6:
        raise ValueError("The band holds fewer than 6 points.")
    w = 2 * np.pi * frequency[inside]
    h = H[inside]
    # Scale the frequency to keep the system well conditioned.
    scale = np.mean(w)
    s = w / scale
    # (H - R)(a0 + j s a1 - s^2) = A, linear in a0, a1, R a0 + A,
    # R a1 and R:  -H s^2 = -H a0 - j s H a1 + c0 + j s c1 - R s^2.
    columns = np.column_stack([-h, -1j * s * h, np.ones(s.size), 1j * s,
                               -s**2])
    system = np.vstack([columns.real, columns.imag])
    target = np.concatenate([(-h * s**2).real, (-h * s**2).imag])
    # a0 and a1 are real; c0, c1 and R are complex.
    real = np.column_stack([system[:, 0], system[:, 1]])
    complexPart = []
    for index in (2, 3, 4):
        column = columns[:, index]
        complexPart.append(np.concatenate([column.real, column.imag]))
        complexPart.append(np.concatenate([-column.imag, column.real]))
    design = np.column_stack([real] + complexPart)
    solution = np.linalg.lstsq(design, target, rcond=None)[0]
    a0, a1 = solution[0], solution[1]
    start = np.array([np.sqrt(abs(a0)), a1 / (2 * np.sqrt(abs(a0)))])

    def linear(parameters):
        # For a frequency and a damping, A and R come from a linear
        # least squares problem.
        s0, zeta = parameters
        shape = 1 / (s0**2 - s**2 + 2j * zeta * s0 * s)
        basis = np.column_stack([shape, np.ones(s.size)])
        amplitudes = np.linalg.lstsq(basis, h, rcond=None)[0]
        return amplitudes, basis @ amplitudes - h

    # The linear solution above is biased by noise, because the measured
    # FRF is among its regressors. It starts a search for the frequency
    # and the damping that leave the smallest error in the FRF itself.
    refined = minimize(lambda parameters: np.sum(np.abs(
        linear(parameters)[1])**2), start, method='Nelder-Mead',
        options={'xatol': 1e-9, 'fatol': 0., 'maxiter': 400})
    best = refined.x if refined.fun <= np.sum(np.abs(
        linear(start)[1])**2) else start
    (A, R), _ = linear(best)
    wr = abs(best[0]) * scale
    return {'frequency': float(wr / (2 * np.pi)),
            'damping': float(best[1] * np.sign(best[0])),
            'constant': complex(A * scale**2),
            'residual': complex(R)}


def mode_shapes(frequency, H, naturalFrequencies):
    """
    Mode shapes from the FRFs of several points, by quadrature picking.

    At a natural frequency the receptance of a lightly damped mode is
    imaginary, and its value at each point is proportional to the mode
    shape there.

    Parameters (default), (type):
    ------------------------------

        * frequency (), (array-like):
            frequencies, in Hz;

        * H (), (array-like):
            receptances, (frequencies, points), all with the force at
            the same point, or all with the response at the same point;

        * naturalFrequencies (), (array-like):
            natural frequencies of the modes, in Hz;

    Return (type):
    --------------

        * shapes (ndarray):
            (modes, points), each scaled so that its largest value is
            +1. Close modes mix into each other's shape.
    """
    frequency = np.asarray(frequency, dtype=float)
    H = np.asarray(H, dtype=complex)
    shapes = []
    for natural in np.atleast_1d(naturalFrequencies):
        row = H[np.argmin(np.abs(frequency - natural))].imag
        shapes.append(row / row[np.argmax(np.abs(row))])
    return np.array(shapes)


def mac(shape1, shape2):
    """
    Modal assurance criterion of two mode shapes:
    |a . b|^2 / ((a . a)(b . b)), 1 when they are the same shape up to
    a scale, 0 when they are orthogonal.
    """
    a = np.asarray(shape1, dtype=complex)
    b = np.asarray(shape2, dtype=complex)
    return float(np.abs(np.vdot(a, b))**2
                 / (np.vdot(a, a).real * np.vdot(b, b).real))


class ModalPanel(Demo):
    """
    A simply supported beam struck at one point and measured at eleven:
    the FRF of one point with the modes found, and the mode shapes taken
    from all the FRFs over the true ones. Striking at a node of a mode
    makes that mode disappear from every FRF.
    """

    title = 'Experimental modal analysis'
    figureSize = (10.5, 7)
    sliders = (('damping', 'Damping ratio [%]', 0.2, 8., 1., 0.1),
               ('hammer', 'Hammer position (fraction of the length)', 0.05,
                0.95, 0.23, 0.01),
               ('noise', 'Measurement noise [dB]', -80., -20., -60., 5.))
    choices = (('method', 'Method', ('least squares fit',
                                     'peak picking')),)
    naturalFrequencies = np.array([40., 160., 360.])
    points = np.linspace(0.05, 0.95, 11)

    def build(self, area):
        grid = area.subgridspec(2, 1, hspace=0.38)
        self.frfAxes = self.figure.add_subplot(grid[0])
        self.shapeAxes = self.figure.add_subplot(grid[1])

    def measure(self):
        """The FRFs of the beam of the panel: frequency, (frequencies,
        points) receptances, and the true shapes."""
        frequency = np.arange(5., 500., 0.25)
        orders = np.arange(1, 4)
        true = np.sin(np.pi * orders[:, None] * self.points[None, :])
        atHammer = np.sin(np.pi * orders * self.values['hammer'])
        zeta = np.full(3, self.values['damping'] / 100.)
        H = frf_from_modes(frequency, self.naturalFrequencies, zeta,
                           true * atHammer[:, None])
        rng = np.random.default_rng(0)
        floor = np.max(np.abs(H)) * 10**(self.values['noise'] / 20)
        H = H + floor * (rng.standard_normal(H.shape)
                         + 1j * rng.standard_normal(H.shape)) / np.sqrt(2)
        return frequency, H, true

    def draw(self):
        frequency, H, true = self.measure()
        reference = H[:, 2]
        # Peaks have to stand clear of the noise that was set.
        picked = peak_picking(frequency, reference, prominence=10.,
                              floor=max(-self.values['noise'] - 20., 6.))
        if self.values['method'] == 'least squares fit':
            self.modes = []
            for mode in picked:
                width = max(8 * mode['frequency']
                            * (mode['damping'] if np.isfinite(
                                mode['damping']) else 0.01), 4.)
                self.modes.append(sdof_fit(
                    frequency, reference,
                    (mode['frequency'] - width, mode['frequency'] + width)))
        else:
            self.modes = picked
        found = [mode['frequency'] for mode in self.modes]
        self.shapes = mode_shapes(frequency, H, found) if found \
            else np.zeros((0, self.points.size))
        axes = self.frfAxes
        axes.clear()
        axes.semilogy(frequency, np.abs(reference), color='C0')
        for mode in self.modes:
            axes.axvline(mode['frequency'], color='C3', linestyle='--',
                         linewidth=0.8)
        axes.set_title('  '.join('%.1f Hz, %.2f %%' % (
            mode['frequency'], 100 * mode['damping'])
            for mode in self.modes), fontsize=9)
        axes.set_xlabel('Frequency [Hz]')
        axes.set_ylabel('Receptance [m/N]')
        axes = self.shapeAxes
        axes.clear()
        for index, shape in enumerate(self.shapes):
            order = int(np.argmin(np.abs(self.naturalFrequencies
                                         - found[index])))
            sign = np.sign(np.dot(shape, true[order])) or 1.
            axes.plot(self.points, true[order] / np.max(np.abs(true[order])),
                      color='0.7', linewidth=3)
            axes.plot(self.points, sign * shape, 'o-', color='C%d' % index,
                      markersize=3)
        axes.axvline(self.values['hammer'], color='k', linestyle=':')
        axes.set_xlabel('Position along the beam (fraction of the length)')
        axes.set_ylabel('Mode shape')
