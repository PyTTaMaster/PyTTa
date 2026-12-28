# -*- coding: utf-8 -*-
"""
Sound insulation of walls made of layers, by transfer matrices.

A wall of infinite extent made of parallel layers, plates, air gaps
and porous fills, is described by one 2 x 2 matrix for each layer,
which ties the pressure and the normal velocity on its two faces for a
plane wave at an angle. The product of the matrices is the wall, and
from it comes the transmission coefficient at that angle,

    tau = |2 / (T11 + T12 cos(theta) / (rho0 c0)
                + T21 rho0 c0 / cos(theta) + T22)|^2

The sound reduction index in a diffuse field is the average of tau over
the angles of incidence, weighted by sin(theta) cos(theta), up to a
limit of about 78 degrees (field incidence), which accounts for the
finite size of real walls.

The layers:

    * a thin plate adds an impedance to the pressure,
      Z = j w m (1 - (f / fc)^2 sin^4(theta) (1 + j eta)), with its
      surface mass m, critical frequency fc and loss factor eta. Below
      fc it is a mass; around fc, at the angle where the trace of the
      sound wave matches the bending wave, it is nearly transparent,
      the coincidence dip;
    * an air gap is a layer of fluid, in which the wave goes on at its
      angle;
    * a porous fill is a fluid with the complex impedance and
      wavenumber of Delany and Bazley, from `pytta.porousfit`. It damps
      the resonances of the cavity.

What this model does not have: the studs and ties that connect the
leaves of a real double wall, which carry sound across the cavity and
set its insulation at middle and high frequencies; the finite size of
the wall, apart from the limit of the angle; and thick plates, with
shear. It is the upper bound of a wall with no bridges. The simpler
formulas of Sharp are in `pytta.edu.insulation`.

The matrices are the usual ones (Allard and Atalla, "Propagation of
sound in porous media"; Vigran, "Building acoustics"), written from
memory and checked by the tests against the mass law, the
mass-air-mass resonance and the coincidence frequency.

Available functions and window:

    >>> pytta.multilayer.plate(surfaceMass, criticalFrequency)
    >>> pytta.multilayer.air(thickness)
    >>> pytta.multilayer.porous(thickness, flowResistivity)
    >>> pytta.multilayer.transmission(layers, frequency, angle)
    >>> pytta.multilayer.reduction_index(layers, frequency)
    >>> pytta.multilayer.WallPanel()
"""

import numpy as np

from .edu._demo import Demo
from .edu.insulation import BANDS, weighted_index
from .porousfit import delany_bazley


__all__ = ['plate', 'air', 'porous', 'transmission', 'reduction_index',
           'WallPanel']

RHO0, C0 = 1.21, 343.


def plate(surfaceMass, criticalFrequency=np.inf, lossFactor=0.01):
    """
    A thin plate.

    Parameters (default), (type):
    ------------------------------

        * surfaceMass (), (float):
            mass per unit area, in kg/m2;

        * criticalFrequency (inf), (float):
            critical frequency, in Hz, e.g. from
            `pytta.edu.insulation.critical_frequency`: about 2500 Hz
            for 12.5 mm of gypsum board. Infinite makes a limp mass;

        * lossFactor (0.01), (float):
            loss factor of the plate, which sets the depth of the
            coincidence dip.
    """
    return ('plate', float(surfaceMass), float(criticalFrequency),
            float(lossFactor))


def air(thickness):
    """An air gap of a given thickness, in metres."""
    return ('air', float(thickness))


def porous(thickness, flowResistivity=10000.):
    """A porous fill of a given thickness, in metres, and flow
    resistivity, in Pa s/m2, by the model of Delany and Bazley."""
    return ('porous', float(thickness), float(flowResistivity))


def _matrix(layer, frequency, angle):
    w = 2 * np.pi * frequency
    ones, zeros = np.ones_like(frequency, dtype=complex), \
        np.zeros_like(frequency, dtype=complex)
    if layer[0] == 'plate':
        _, mass, critical, loss = layer
        bending = (frequency / critical)**2 * np.sin(angle)**4
        Z = 1j * w * mass * (1 - bending * (1 + 1j * loss))
        return np.array([[ones, Z], [zeros, ones]])
    if layer[0] == 'air':
        thickness = layer[1]
        k = w / C0 + 0j
        zc = RHO0 * C0 * ones
    elif layer[0] == 'porous':
        thickness = layer[1]
        zc, k, _ = delany_bazley(frequency, layer[2])
    else:
        raise ValueError("A layer comes from 'plate', 'air' or 'porous'.")
    # The trace of the wave along the wall is that of the incident
    # wave in every layer.
    kz = np.sqrt(k**2 - (w / C0 * np.sin(angle))**2)
    Z = zc * k / kz
    return np.array([[np.cos(kz * thickness), 1j * Z * np.sin(kz * thickness)],
                     [1j * np.sin(kz * thickness) / Z,
                      np.cos(kz * thickness)]])


def transmission(layers, frequency, angle=0.):
    """
    Transmission coefficient of a wall for a plane wave at an angle.

    Parameters (default), (type):
    ------------------------------

        * layers (), (list):
            the layers from the source side to the other, each from
            `plate`, `air` or `porous`;

        * frequency (), (array-like):
            frequencies, in Hz;

        * angle (0.), (float):
            angle of incidence, in degrees from the normal;

    Return (type):
    --------------

        * tau (ndarray):
            transmitted over incident sound power, at each frequency.
    """
    frequency = np.atleast_1d(np.asarray(frequency, dtype=float))
    theta = np.radians(angle)
    total = np.array([[np.ones_like(frequency, dtype=complex),
                       np.zeros_like(frequency, dtype=complex)],
                      [np.zeros_like(frequency, dtype=complex),
                       np.ones_like(frequency, dtype=complex)]])
    for layer in layers:
        matrix = _matrix(layer, frequency, theta)
        total = np.einsum('ijf,jkf->ikf', total, matrix)
    Z0 = RHO0 * C0 / np.cos(theta)
    return np.abs(2 / (total[0, 0] + total[0, 1] / Z0 + total[1, 0] * Z0
                       + total[1, 1]))**2


def reduction_index(layers, frequency, limitAngle=78., numAngles=120):
    """
    Sound reduction index of a wall in a diffuse field.

    Parameters (default), (type):
    ------------------------------

        * layers (), (list):
            as in `transmission`;

        * frequency (), (array-like):
            frequencies, in Hz;

        * limitAngle (78.), (float):
            largest angle of incidence of the average, in degrees. 78
            is the usual field incidence; 90 is the ideal diffuse
            field, which gives less insulation than real walls show;

        * numAngles (120), (int):
            number of angles of the average;

    Return (type):
    --------------

        * R (ndarray):
            -10 lg of the transmission coefficient averaged over the
            angles with the weight sin(theta) cos(theta), in dB.
    """
    frequency = np.atleast_1d(np.asarray(frequency, dtype=float))
    # Midpoints, to stay away from grazing incidence.
    angles = (np.arange(numAngles) + 0.5) * limitAngle / numAngles
    weights = np.sin(np.radians(angles)) * np.cos(np.radians(angles))
    tau = sum(weight * transmission(layers, frequency, angle)
              for weight, angle in zip(weights, angles)) / np.sum(weights)
    return -10 * np.log10(tau)


class WallPanel(Demo):
    """
    A wall built from layers: its sound reduction index in one-third
    octave bands, with the weighted index R_w, against a single leaf of
    the same total mass. The cavity turns one resonance into a steep
    rise above it; the fill takes the cavity resonances out; and the
    coincidence of the leaves shows as a dip.
    """

    title = 'Multilayer wall'
    figureSize = (10.5, 7)
    sliders = (('mass', 'Mass of each leaf [kg/m2]', 5., 40., 10., 0.5),
               ('critical', 'Critical frequency of the leaves [Hz]', 500.,
                5000., 2500., 100.),
               ('cavity', 'Cavity depth [mm]', 10., 300., 75., 5.),
               ('resistivity', 'Flow resistivity of the fill [kPa s/m2]',
                2., 60., 10., 1.))
    choices = (('wall', 'Wall', ('double, filled', 'double, empty',
                                 'single leaf', 'triple, filled')),)

    def build(self, area):
        self.axes = self.figure.add_subplot(area)

    def layers(self):
        """The layers of the wall of the panel."""
        leaf = plate(self.values['mass'], self.values['critical'])
        depth = self.values['cavity'] / 1000.
        fill = porous(depth, 1000 * self.values['resistivity'])
        kind = self.values['wall']
        if kind == 'single leaf':
            return [leaf]
        if kind == 'double, empty':
            return [leaf, air(depth), leaf]
        if kind == 'double, filled':
            return [leaf, fill, leaf]
        return [leaf, fill, leaf, fill, leaf]

    def draw(self):
        layers = self.layers()
        self.R = reduction_index(layers, BANDS)
        self.Rw = weighted_index(self.R)[0]
        leaves = sum(1 for layer in layers if layer[0] == 'plate')
        single = [plate(leaves * self.values['mass'],
                        self.values['critical'] / leaves)]
        self.single = reduction_index(single, BANDS)
        self.singleRw = weighted_index(self.single)[0]
        axes = self.axes
        axes.clear()
        axes.semilogx(BANDS, self.single, 'o--', color='0.6', markersize=3,
                      label='one leaf of the same mass, Rw %d dB'
                      % self.singleRw)
        axes.semilogx(BANDS, self.R, 'o-', color='C0', markersize=4,
                      label='this wall, Rw %d dB' % self.Rw)
        axes.set_xticks([125, 250, 500, 1000, 2000])
        axes.set_xticklabels(['125', '250', '500', '1k', '2k'])
        axes.set_ylim(0, 100)
        axes.set_xlabel('Frequency [Hz]')
        axes.set_ylabel('Sound reduction index [dB]')
        axes.legend(loc='upper left', fontsize=8)
