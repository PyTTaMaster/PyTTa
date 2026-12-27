# -*- coding: utf-8 -*-
"""
Reactive silencers in ducts, by transfer matrices.

Below the frequency at which a duct carries only plane waves, each piece
of a silencer is a matrix that takes the sound pressure p and the volume
velocity q at its outlet to those at its inlet, and a silencer is the
product of the matrices of its pieces:

    * a straight duct of length L and area S:
      [[cos kL, j Z sin kL], [j sin kL / Z, cos kL]], with Z = rho c / S;
    * a side branch of impedance Zb, such as a resonator on the wall of
      the duct: [[1, 0], [1 / Zb, 1]].

The transmission loss, between ducts of the same area with no reflection
at the end, is TL = 20 lg(|A + B / Z + C Z + D| / 2) for the matrix
[[A, B], [C, D]].

Three classic silencers come out of this:

    * the expansion chamber, whose loss depends on the ratio m of the
      areas and on its length: TL = 10 lg(1 + 1/4 (m - 1/m)^2 sin^2 kL),
      highest when the chamber is a quarter of a wavelength long and
      zero when it is half;
    * the Helmholtz resonator as a side branch, which takes one
      frequency out;
    * the quarter-wave tube as a side branch, which takes out the
      frequency at which it is a quarter of a wavelength long, and its
      odd multiples.

The models have no flow, no losses in the main duct and plane waves only,
so they hold below about 1.84 c / (pi d) for a duct of diameter d. The
neck of the resonator has the end corrections of a flanged opening on both
sides, 0.85 of its radius each.

Available functions and windows:

    >>> pytta.edu.mufflers.duct(frequencies, length, area)
    >>> pytta.edu.mufflers.branch(impedance)
    >>> pytta.edu.mufflers.chain(*matrices)
    >>> pytta.edu.mufflers.transmission_loss(matrix, area)
    >>> pytta.edu.mufflers.expansion_chamber(frequencies, length, ratio)
    >>> pytta.edu.mufflers.helmholtz_impedance(frequencies, volume,
    ...                                        neckLength, neckRadius)
    >>> pytta.edu.mufflers.quarter_wave_impedance(frequencies, length, area)
    >>> pytta.edu.mufflers.MufflerDemo()
"""

import numpy as np

from ._demo import Demo


__all__ = ['duct', 'branch', 'chain', 'transmission_loss',
           'expansion_chamber', 'helmholtz_impedance',
           'quarter_wave_impedance', 'MufflerDemo']

RHO0, C0 = 1.21, 343.


def duct(frequencies, length, area):
    """
    Transfer matrix of a straight duct, for plane waves with no flow
    and no losses.

    Return (type):
    --------------

        * matrix (ndarray):
            (frequencies, 2, 2), complex: [p, q] at the inlet is the
            matrix times [p, q] at the outlet.
    """
    k = 2 * np.pi * np.atleast_1d(np.asarray(frequencies, dtype=float)) / C0
    Z = RHO0 * C0 / area
    matrix = np.empty((k.size, 2, 2), dtype=complex)
    matrix[:, 0, 0] = matrix[:, 1, 1] = np.cos(k * length)
    matrix[:, 0, 1] = 1j * Z * np.sin(k * length)
    matrix[:, 1, 0] = 1j * np.sin(k * length) / Z
    return matrix


def branch(impedance):
    """
    Transfer matrix of a side branch with the given acoustic impedance
    at each frequency, in Pa s/m3: the pressure is the same on both
    sides of the branch, and the branch takes p / Zb of the volume
    velocity.
    """
    Zb = np.atleast_1d(np.asarray(impedance, dtype=complex))
    matrix = np.zeros((Zb.size, 2, 2), dtype=complex)
    matrix[:, 0, 0] = matrix[:, 1, 1] = 1
    with np.errstate(divide='ignore'):
        matrix[:, 1, 0] = 1 / Zb
    return matrix


def chain(*matrices):
    """Matrix of pieces in a row, from the inlet to the outlet."""
    total = matrices[0]
    for matrix in matrices[1:]:
        total = np.einsum('fij,fjk->fik', total, matrix)
    return total


def transmission_loss(matrix, area):
    """
    Transmission loss of a silencer between two ducts of the same area,
    in dB: 20 lg(|A + B / Z + C Z + D| / 2), with Z = rho c / S of those
    ducts.
    """
    Z = RHO0 * C0 / area
    total = matrix[:, 0, 0] + matrix[:, 0, 1] / Z + matrix[:, 1, 0] * Z \
        + matrix[:, 1, 1]
    return 20 * np.log10(np.abs(total) / 2)


def expansion_chamber(frequencies, length, ratio):
    """
    Transmission loss of an expansion chamber, in dB:
    10 lg(1 + 1/4 (m - 1/m)^2 sin^2(k L)), with the ratio m of the area
    of the chamber to the area of the duct.
    """
    k = 2 * np.pi * np.asarray(frequencies, dtype=float) / C0
    return 10 * np.log10(1 + 0.25 * (ratio - 1 / ratio)**2
                         * np.sin(k * length)**2)


def helmholtz_impedance(frequencies, volume, neckLength, neckRadius,
                        resistance=0.):
    """
    Acoustic impedance of a Helmholtz resonator at the wall of a duct:
    Ra + j (w Ma - 1 / (w Ca)), with Ca = V / (rho c^2) and
    Ma = rho (l + 1.7 a) / (pi a^2), the neck with the end corrections
    of a flanged opening on both sides.

    Return (type):
    --------------

        * Zb (ndarray):
            impedance at each frequency, in Pa s/m3;

        * f0 (float):
            resonance frequency, in Hz.
    """
    w = 2 * np.pi * np.asarray(frequencies, dtype=float)
    Ca = volume / (RHO0 * C0**2)
    Ma = RHO0 * (neckLength + 1.7 * neckRadius) / (np.pi * neckRadius**2)
    with np.errstate(divide='ignore'):
        Zb = resistance + 1j * (w * Ma - 1 / (w * Ca))
    return Zb, float(1 / (2 * np.pi * np.sqrt(Ma * Ca)))


def quarter_wave_impedance(frequencies, length, area):
    """
    Acoustic impedance of a tube closed at its far end, seen from the
    duct: -j (rho c / S) cot(k L). It is zero where the tube is a
    quarter of a wavelength long, at c / (4 L) and its odd multiples.
    """
    k = 2 * np.pi * np.asarray(frequencies, dtype=float) / C0
    with np.errstate(divide='ignore'):
        return -1j * RHO0 * C0 / area / np.tan(k * length)


class MufflerDemo(Demo):
    """
    The transmission loss of three reactive silencers on a duct of
    50 mm of diameter, each with its sizes on sliders.
    """

    title = 'Reactive silencers'
    ductRadius = 0.025
    sliders = (('length', 'Chamber or tube length [mm]', 50., 1000., 300.,
                10.),
               ('ratio', 'Area ratio of the chamber', 1., 30., 9., 0.5),
               ('volume', 'Resonator volume [ml]', 50., 3000., 500., 10.),
               ('neck', 'Resonator neck length [mm]', 5., 100., 30., 1.))
    choices = (('kind', 'Silencer', ('expansion chamber',
                                     'Helmholtz resonator',
                                     'quarter-wave tube')),)

    def build(self, area):
        self.axes = self.figure.add_subplot(area)
        self.axes.set_xlabel('Frequency [Hz]')
        self.axes.set_ylabel('Transmission loss [dB]')
        self._frequency = np.linspace(10., 2000., 1200)
        self._curve, = self.axes.plot(self._frequency, 0 * self._frequency,
                                      color='tab:blue')
        self.axes.set_ylim(0, 60)

    def curve(self):
        """Transmission loss at the frequencies of the plot, in dB."""
        f, v = self._frequency, self.values
        area = np.pi * self.ductRadius**2
        if v['kind'] == 'expansion chamber':
            matrix = duct(f, v['length'] / 1000, v['ratio'] * area)
        elif v['kind'] == 'Helmholtz resonator':
            Zb, _ = helmholtz_impedance(f, v['volume'] * 1e-6,
                                        v['neck'] / 1000, 0.01)
            matrix = branch(Zb)
        else:
            matrix = branch(quarter_wave_impedance(f, v['length'] / 1000,
                                                   area))
        with np.errstate(divide='ignore'):
            return transmission_loss(matrix, area)

    @property
    def tuned(self):
        """Frequency of the highest loss of the silencer, in Hz: a
        quarter of a wavelength in the chamber or in the tube, or the
        resonance of the resonator."""
        v = self.values
        if v['kind'] == 'Helmholtz resonator':
            return helmholtz_impedance(1., v['volume'] * 1e-6,
                                       v['neck'] / 1000, 0.01)[1]
        return C0 / (4 * v['length'] / 1000)

    def draw(self):
        self._curve.set_ydata(np.minimum(self.curve(), 80.))
        self.axes.set_title('%s, tuned to %.0f Hz'
                            % (self.values['kind'], self.tuned), fontsize=9)
