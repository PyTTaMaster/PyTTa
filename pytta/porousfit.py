# -*- coding: utf-8 -*-
"""
Flow resistivity of a porous absorber from its measured absorption: an
inverse characterization with the model of Delany and Bazley.

The absorption of a layer of mineral wool or foam on a rigid wall is
set, to a good approximation, by one property of the material, its flow
resistivity sigma, the pressure needed to push air through it. The
empirical model of Delany and Bazley gives the characteristic impedance
and the wavenumber of the material from X = rho0 f / sigma:

    z_c = rho0 c0 (1 + 0.0571 X^-0.754 - j 0.087 X^-0.732)
    k   = (w / c0) (1 + 0.0978 X^-0.700 - j 0.189 X^-0.595)

and a layer of thickness L on a rigid wall has the surface impedance
z = -j z_c cot(k L), from which the absorption follows. Measuring sigma
needs a dedicated rig (ISO 9053). Here it is found the other way
around: the sigma whose predicted absorption is closest to the one
measured in an impedance tube.

The model was read in a thesis that quotes it; it holds for
0.01 < X < 1 and for fibrous materials of high porosity. Outside that
range, and for materials with a stiff frame or closed cells, the fit
gives a number that does not mean a flow resistivity.

Available functions and window:

    >>> pytta.porousfit.delany_bazley(frequency, flowResistivity)
    >>> pytta.porousfit.layer_absorption(frequency, flowResistivity,
    ...                                  thickness)
    >>> pytta.porousfit.fit_flow_resistivity(frequency, alpha, thickness)
    >>> pytta.porousfit.read_absorption(fileName)
    >>> pytta.porousfit.PorousFitPanel()
"""

import numpy as np
from scipy.optimize import minimize_scalar

from .edu._demo import Demo


__all__ = ['delany_bazley', 'layer_absorption', 'fit_flow_resistivity',
           'read_absorption', 'PorousFitPanel']

RHO0, C0 = 1.21, 343.


def delany_bazley(frequency, flowResistivity):
    """
    Characteristic impedance and wavenumber of a porous material.

    Parameters (default), (type):
    ------------------------------

        * frequency (), (array-like):
            frequencies, in Hz;

        * flowResistivity (), (float):
            flow resistivity sigma, in Pa s/m2 (rayl/m). Mineral wools
            have from about 5000 to 50000;

    Return (type):
    --------------

        * zc (ndarray):
            characteristic impedance, in Pa s/m;

        * k (ndarray):
            complex wavenumber, in rad/m, with a negative imaginary
            part for the convention exp(j w t);

        * valid (ndarray of bool):
            True where 0.01 < X < 1, the range of the model.
    """
    frequency = np.asarray(frequency, dtype=float)
    X = RHO0 * frequency / flowResistivity
    zc = RHO0 * C0 * (1 + 0.0571 * X**-0.754 - 0.087j * X**-0.732)
    k = 2 * np.pi * frequency / C0 * (1 + 0.0978 * X**-0.700
                                      - 0.189j * X**-0.595)
    return zc, k, (X > 0.01) & (X < 1.)


def layer_absorption(frequency, flowResistivity, thickness, airGap=0.):
    """
    Normal-incidence absorption coefficient of a porous layer in front
    of a rigid wall.

    Parameters (default), (type):
    ------------------------------

        * frequency, flowResistivity:
            as in `delany_bazley`;

        * thickness (), (float):
            thickness of the layer, in metres;

        * airGap (0.), (float):
            depth of an air gap between the layer and the wall, in
            metres;

    Return (type):
    --------------

        * alpha (ndarray):
            absorption coefficient at each frequency.
    """
    frequency = np.asarray(frequency, dtype=float)
    zc, k, _ = delany_bazley(frequency, flowResistivity)
    if airGap > 0:
        with np.errstate(divide='ignore'):
            back = -1j * RHO0 * C0 / np.tan(2 * np.pi * frequency * airGap
                                            / C0)
        tangent = np.tan(k * thickness)
        z = zc * (back + 1j * zc * tangent) / (zc + 1j * back * tangent)
    else:
        z = -1j * zc / np.tan(k * thickness)
    reflection = (z - RHO0 * C0) / (z + RHO0 * C0)
    return 1 - np.abs(reflection)**2


def fit_flow_resistivity(frequency, alpha, thickness, airGap=0.,
                         bounds=(500., 500000.)):
    """
    Flow resistivity whose predicted absorption is closest to a
    measured one.

    Parameters (default), (type):
    ------------------------------

        * frequency (), (array-like):
            frequencies of the measurement, in Hz;

        * alpha (), (array-like):
            measured normal-incidence absorption coefficient, e.g. from
            an impedance tube;

        * thickness (), (float), airGap (0.), (float):
            thickness of the sample and air gap behind it, in metres;

        * bounds (500., 500000.), (tuple):
            range searched, in Pa s/m2;

    Return (type):
    --------------

        * result (dict):
            'flowResistivity', in Pa s/m2; 'residual', the rms
            difference between the measured and the fitted absorption;
            'alpha', the fitted absorption; and 'validFraction', the
            fraction of the frequencies inside the range of the model.
            A residual above some 0.05 says that the model does not
            describe the sample.
    """
    frequency = np.asarray(frequency, dtype=float)
    alpha = np.asarray(alpha, dtype=float)

    def error(logSigma):
        return np.mean((layer_absorption(frequency, 10**logSigma, thickness,
                                         airGap) - alpha)**2)

    # A coarse search first: the error can have more than one valley.
    grid = np.linspace(np.log10(bounds[0]), np.log10(bounds[1]), 60)
    start = grid[np.argmin([error(value) for value in grid])]
    step = grid[1] - grid[0]
    found = minimize_scalar(error, bounds=(start - step, start + step),
                            method='bounded')
    sigma = 10**found.x
    return {'flowResistivity': float(sigma),
            'residual': float(np.sqrt(found.fun)),
            'alpha': layer_absorption(frequency, sigma, thickness, airGap),
            'validFraction': float(np.mean(delany_bazley(frequency,
                                                         sigma)[2]))}


def read_absorption(fileName):
    """
    Read a measured absorption coefficient from a text file.

    Parameters (default), (type):
    ------------------------------

        * fileName (), (str):
            a text or CSV file with one frequency on each line: the
            frequency in Hz and the absorption coefficient, separated
            by a comma, a semicolon, a tab or spaces. Lines that do not
            start with a number, such as a title or the names of the
            columns, are skipped, and more columns are ignored. With
            semicolons or tabs between the columns, a comma inside a
            number is taken as its decimal mark. Coefficients written
            as percentages, with values above 1.5, are divided by 100;

    Return (type):
    --------------

        * frequency (ndarray):
            frequencies, in Hz, rising;

        * alpha (ndarray):
            absorption coefficient at each one.
    """
    rows = []
    with open(fileName, encoding='utf-8', errors='replace') as file:
        for line in file:
            line = line.strip()
            if ';' in line or '\t' in line:
                fields = [field.strip().replace(',', '.') for field
                          in line.replace('\t', ';').split(';')]
            else:
                fields = line.replace(',', ' ').split()
            try:
                rows.append((float(fields[0]), float(fields[1])))
            except (ValueError, IndexError):
                continue
    if len(rows) < 3:
        raise ValueError("The file needs at least three lines with a "
                         "frequency and an absorption coefficient.")
    rows.sort()
    frequency, alpha = np.array(rows).T
    if np.max(alpha) > 1.5:
        alpha = alpha / 100.
    if np.any(frequency <= 0) or np.any(alpha < -0.05) \
            or np.any(alpha > 1.2):
        raise ValueError("The second column does not look like an "
                         "absorption coefficient, from 0 to 1.")
    return frequency, alpha


class PorousFitPanel(Demo):
    """
    A simulated impedance tube measurement of a porous layer, with
    measurement error, and the flow resistivity found from it. A thin
    sample, or one measured only at low frequencies, pins the result
    less well.

    A measured absorption coefficient is loaded from a text or CSV file
    named at the foot of the window (see `read_absorption`). The
    thickness of the sample and the air gap behind it are then set to
    those of the measurement, and the highest frequency used in the fit
    can be lowered; the true flow resistivity and the error of the
    simulation no longer apply. The title says how well the model
    follows the measurement and how much of it lies in the range of the
    model.
    """

    title = 'Flow resistivity from absorption'
    figureSize = (10.5, 6.5)
    sliders = (('sigma', 'True flow resistivity [kPa s/m2]', 2., 80., 15.,
                1.),
               ('thickness', 'Thickness of the sample [mm]', 10., 100., 50.,
                5.),
               ('error', 'Measurement error (standard deviation)', 0., 0.1,
                0.02, 0.005),
               ('top', 'Highest frequency measured [Hz]', 500., 6300.,
                4000., 100.),
               ('gap', 'Air gap behind the sample [mm]', 0., 200., 0., 5.))
    choices = (('data', 'Measurement', ('simulated', 'file')),)
    figureSize = (10.5, 7.5)

    def build(self, area):
        self.axes = self.figure.add_subplot(area)

    def _build_extras(self):
        self.measurement = None
        self._dataBox, self._load_clicked = self._file_row(
            'Absorption file (.csv, .txt)', self.load_data)

    def load_data(self, fileName):
        """Take the absorption coefficient of a file, read with
        `read_absorption`, as the measurement of the window."""
        self.measurement = read_absorption(fileName)
        self.set(data='file')

    def draw(self):
        thickness = self.values['thickness'] / 1000.
        gap = self.values['gap'] / 1000.
        fromFile = self.values['data'] == 'file' \
            and self.measurement is not None
        if fromFile:
            frequency, measured = self.measurement
            # The fit uses the frequencies up to the highest one set,
            # when at least three are left.
            used = frequency <= self.values['top']
            if np.count_nonzero(used) < 3:
                used = np.ones(frequency.size, dtype=bool)
        else:
            frequency = np.geomspace(100., self.values['top'], 40)
            true = layer_absorption(frequency, 1000 * self.values['sigma'],
                                    thickness, gap)
            rng = np.random.default_rng(0)
            measured = np.clip(true + self.values['error']
                               * rng.standard_normal(true.size), 0., 1.)
            used = np.ones(frequency.size, dtype=bool)
        self.frequency, self.measured, self.used = frequency, measured, used
        self.result = fit_flow_resistivity(frequency[used], measured[used],
                                           thickness, gap)
        #: The fitted curve at every frequency of the measurement.
        self.fitted = layer_absorption(frequency,
                                       self.result['flowResistivity'],
                                       thickness, gap)
        axes = self.axes
        axes.clear()
        axes.semilogx(frequency[used], measured[used], 'o', color='0.4',
                      markersize=4, label='measured')
        if not np.all(used):
            axes.semilogx(frequency[~used], measured[~used], 'x',
                          color='0.6', markersize=4,
                          label='measured, not used')
        axes.semilogx(frequency, self.fitted, color='C3', label='fitted')
        axes.set_ylim(0, 1.05)
        axes.set_xlabel('Frequency [Hz]')
        axes.set_ylabel('Absorption coefficient')
        axes.legend(loc='lower right', fontsize=8)
        residual, valid = self.result['residual'], \
            self.result['validFraction']
        if residual > 0.05:
            verdict = 'the model does not follow this sample'
        elif valid < 0.5:
            verdict = 'mostly outside the range of the model'
        else:
            verdict = 'the model follows the measurement'
        self.verdict = verdict
        axes.set_title('Found %.1f kPa s/m2, residual %.3f, %.0f %% of '
                       'the points in the range of the model: %s' % (
                           self.result['flowResistivity'] / 1000., residual,
                           100 * valid, verdict), fontsize=9)
