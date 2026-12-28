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
    >>> pytta.porousfit.PorousFitPanel()
"""

import numpy as np
from scipy.optimize import minimize_scalar

from .edu._demo import Demo


__all__ = ['delany_bazley', 'layer_absorption', 'fit_flow_resistivity',
           'PorousFitPanel']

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


class PorousFitPanel(Demo):
    """
    A simulated impedance tube measurement of a porous layer, with
    measurement error, and the flow resistivity found from it. A thin
    sample, or one measured only at low frequencies, pins the result
    less well.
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
                4000., 100.))

    def build(self, area):
        self.axes = self.figure.add_subplot(area)

    def draw(self):
        frequency = np.geomspace(100., self.values['top'], 40)
        thickness = self.values['thickness'] / 1000.
        true = layer_absorption(frequency, 1000 * self.values['sigma'],
                                thickness)
        rng = np.random.default_rng(0)
        measured = np.clip(true + self.values['error']
                           * rng.standard_normal(true.size), 0., 1.)
        self.result = fit_flow_resistivity(frequency, measured, thickness)
        axes = self.axes
        axes.clear()
        axes.semilogx(frequency, measured, 'o', color='0.4', markersize=4,
                      label='measured')
        axes.semilogx(frequency, self.result['alpha'], color='C3',
                      label='fitted')
        axes.set_ylim(0, 1.05)
        axes.set_xlabel('Frequency [Hz]')
        axes.set_ylabel('Absorption coefficient')
        axes.legend(loc='lower right', fontsize=8)
        axes.set_title('Found %.1f kPa s/m2, residual %.3f' % (
            self.result['flowResistivity'] / 1000., self.result['residual']),
            fontsize=9)
