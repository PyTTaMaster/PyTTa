# -*- coding: utf-8 -*-
"""
Microperforated panel absorbers, by the model of Maa.

A thin panel with holes of less than a millimetre, in front of an air
cavity, absorbs sound without any fibrous material: the air moving in
such small holes is slowed by viscosity, which gives the resistance
that an ordinary perforated panel has to borrow from a porous layer.
With the right hole diameter the resistance is close to the impedance
of air, and the absorber is broad, one to two octaves wide around the
resonance of the mass of air in the holes against the stiffness of the
cavity.

The impedance of the panel over rho0 c0 is

    r = (32 eta t / (sigma rho0 c0 d^2))
        ((1 + k^2 / 32)^(1/2) + (2^(1/2) / 32) k d / t)
    w m = (w t / (sigma c0))
          (1 + (9 + k^2 / 2)^(-1/2) + 0.85 d / t)

with the hole diameter d, the thickness t, the perforation ratio sigma
and the perforation constant k = d (w rho0 / (4 eta))^(1/2), the ratio
of the hole radius to the viscous boundary layer. The cavity of depth D
adds -j cot(w D / c0), and at normal incidence
alpha = 4 r / ((1 + r)^2 + (w m - cot(w D / c0))^2).

Reference: D.-Y. Maa, "Potential of microperforated panel absorber",
J. Acoust. Soc. Am. 104 (1998). The expressions were written from memory
and compared, term by term, with their form in a thesis on microperforated
panels in the library. They hold for holes far apart against their
diameter and for k between about 1 and 10.

Available functions and window:

    >>> pytta.mpp.impedance(frequency, holeDiameter, thickness, perforation)
    >>> pytta.mpp.absorption(frequency, holeDiameter, thickness,
    ...                      perforation, cavity)
    >>> pytta.mpp.MPPPanel()
"""

import numpy as np

from .edu._demo import Demo


__all__ = ['impedance', 'absorption', 'MPPPanel']

RHO0, C0, ETA = 1.21, 343., 1.81e-5


def impedance(frequency, holeDiameter, thickness, perforation):
    """
    Specific acoustic impedance of a microperforated panel, over
    rho0 c0.

    Parameters (default), (type):
    ------------------------------

        * frequency (), (array-like):
            frequencies, in Hz;

        * holeDiameter (), (float):
            diameter d of the holes, in metres;

        * thickness (), (float):
            thickness t of the panel, in metres;

        * perforation (), (float):
            perforation ratio sigma, the area of the holes over the
            area of the panel, e.g. 0.01 for 1 %;

    Return (type):
    --------------

        * z (ndarray):
            complex, r + j w m;

        * k (ndarray):
            perforation constant at each frequency.
    """
    w = 2 * np.pi * np.asarray(frequency, dtype=float)
    k = holeDiameter * np.sqrt(w * RHO0 / (4 * ETA))
    r = 32 * ETA * thickness / (perforation * RHO0 * C0 * holeDiameter**2) \
        * (np.sqrt(1 + k**2 / 32)
           + np.sqrt(2) / 32 * k * holeDiameter / thickness)
    wm = w * thickness / (perforation * C0) \
        * (1 + 1 / np.sqrt(9 + k**2 / 2) + 0.85 * holeDiameter / thickness)
    return r + 1j * wm, k


def absorption(frequency, holeDiameter, thickness, perforation, cavity):
    """
    Normal-incidence absorption coefficient of a microperforated panel
    in front of an air cavity with a rigid back.

    Parameters (default), (type):
    ------------------------------

        * frequency, holeDiameter, thickness, perforation:
            as in `impedance`;

        * cavity (), (float):
            depth D of the cavity, in metres;

    Return (type):
    --------------

        * alpha (ndarray):
            absorption coefficient at each frequency;

        * z (ndarray):
            impedance of the whole absorber over rho0 c0. Its imaginary
            part is zero at the resonance, close to which the
            absorption is highest, about 4 r / (1 + r)^2.
    """
    frequency = np.asarray(frequency, dtype=float)
    panel, _ = impedance(frequency, holeDiameter, thickness, perforation)
    with np.errstate(divide='ignore'):
        z = panel - 1j / np.tan(2 * np.pi * frequency * cavity / C0)
    return 4 * z.real / ((1 + z.real)**2 + z.imag**2), z


class MPPPanel(Demo):
    """
    A microperforated panel absorber: its absorption along frequency,
    and the resistance and reactance of the panel and of the whole
    absorber. Smaller holes raise the resistance and widen the band; a
    deeper cavity lowers the resonance.
    """

    title = 'Microperforated panel absorber'
    figureSize = (10.5, 7)
    sliders = (('diameter', 'Hole diameter [mm]', 0.1, 1.5, 0.4, 0.05),
               ('thickness', 'Panel thickness [mm]', 0.2, 3., 0.5, 0.1),
               ('perforation', 'Perforation [%]', 0.2, 5., 1., 0.1),
               ('cavity', 'Cavity depth [mm]', 10., 200., 50., 5.))

    def build(self, area):
        grid = area.subgridspec(2, 1, hspace=0.38)
        self.absorptionAxes = self.figure.add_subplot(grid[0])
        self.impedanceAxes = self.figure.add_subplot(grid[1])

    def draw(self):
        frequency = np.geomspace(63., 6300., 400)
        arguments = (self.values['diameter'] / 1000.,
                     self.values['thickness'] / 1000.,
                     self.values['perforation'] / 100.)
        alpha, z = absorption(frequency, *arguments,
                              self.values['cavity'] / 1000.)
        self.frequency, self.alpha = frequency, alpha
        #: Frequency of the highest absorption, and that absorption.
        self.resonance = float(frequency[np.argmax(alpha)])
        self.peak = float(np.max(alpha))
        half = frequency[alpha >= 0.5]
        #: Width of the band with half absorption or more, in octaves.
        self.octaves = float(np.log2(half[-1] / half[0])) if half.size \
            else 0.
        axes = self.absorptionAxes
        axes.clear()
        axes.semilogx(frequency, alpha, color='C0')
        axes.set_ylim(0, 1.05)
        axes.set_xlabel('Frequency [Hz]')
        axes.set_ylabel('Absorption coefficient')
        axes.set_title('Peak of %.2f at %.0f Hz, %.1f octaves above 0.5'
                       % (self.peak, self.resonance, self.octaves),
                       fontsize=9)
        axes = self.impedanceAxes
        axes.clear()
        axes.semilogx(frequency, z.real, color='C3', label='resistance')
        axes.semilogx(frequency, z.imag, color='C2', label='reactance')
        axes.axhline(1., color='0.6', linestyle=':')
        axes.axhline(0., color='0.6', linewidth=0.6)
        axes.set_ylim(-6, 6)
        axes.set_xlabel('Frequency [Hz]')
        axes.set_ylabel('Impedance over that of air')
        axes.legend(loc='upper left', fontsize=8)
