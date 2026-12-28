# -*- coding: utf-8 -*-
"""
Diffusion of sound by a surface: the diffusion coefficient, and a
prediction for Schroeder diffusers.

A diffuser is judged by how evenly it spreads a reflection over the
directions. The sound reflected from the surface is measured on a
semicircle of receivers, and the diffusion coefficient is computed from
the levels L_i of that polar response:

    d = ((sum of 10^(L_i/10))^2 - sum of (10^(L_i/10))^2)
        / ((n - 1) sum of (10^(L_i/10))^2)

It is the autocorrelation of the polar response: 1 when all the
receivers get the same energy and 0 when one gets it all. A plane panel
of finite size already spreads sound at low frequencies, by diffraction
at its edges, so the result is also given relative to a flat reference
of the same size: d_n = (d - d_ref) / (1 - d_ref).

This is the coefficient of AES-4id-2001 and of ISO 17497-2, the
directional diffusion coefficient. It is not the random-incidence
scattering coefficient of ISO 17497-1, measured on a turntable in a
reverberation room, which is the one used in geometrical room acoustics
models.

For a prediction, `polar_response` gives the far-field response of a
surface made of strips of different depths by the simplest model: each
strip reflects with the phase of the path down and up its well, and the
contributions are added as in Fraunhofer diffraction. It leaves out the
coupling between wells, the losses in them and their finite width, and
is good for the shape of the lobes, not for exact levels.
`quadratic_residue` gives the depths of the diffuser of Schroeder.

The equation of the coefficient is not legible in the text of the
draft ISO/CD 17497-2 that I have, and was written from the definition of
Cox and D'Antonio, "Acoustic absorbers and diffusers", from memory. The
tests check its limits.

Available functions and window:

    >>> pytta.diffusion.diffusion_coefficient(levels)
    >>> pytta.diffusion.normalized_coefficient(d, dReference)
    >>> pytta.diffusion.quadratic_residue(prime, designFrequency)
    >>> pytta.diffusion.polar_response(depths, wellWidth, frequency)
    >>> pytta.diffusion.DiffuserPanel()
"""

import numpy as np

from .edu._demo import Demo


__all__ = ['diffusion_coefficient', 'normalized_coefficient',
           'quadratic_residue', 'polar_response', 'DiffuserPanel']


def diffusion_coefficient(levels, axis=-1):
    """
    Diffusion coefficient of a polar response.

    Parameters (default), (type):
    ------------------------------

        * levels (), (array-like):
            levels at the receivers, in dB, evenly spaced on the arc,
            e.g. (frequencies, receivers);

        * axis (-1), (int):
            axis of the receivers;

    Return (type):
    --------------

        * d (ndarray):
            from 0, all the energy at one receiver, to 1, the same at
            all of them.
    """
    energy = 10**(np.asarray(levels, dtype=float) / 10)
    count = energy.shape[axis]
    total = np.sum(energy, axis=axis)
    squares = np.sum(energy**2, axis=axis)
    return (total**2 - squares) / ((count - 1) * squares)


def normalized_coefficient(d, dReference):
    """
    Normalized diffusion coefficient, (d - d_ref) / (1 - d_ref), with
    the coefficient of a flat surface of the same size at the same
    frequency. It takes out the diffusion that the edges give.
    """
    d = np.asarray(d, dtype=float)
    dReference = np.asarray(dReference, dtype=float)
    return (d - dReference) / (1 - dReference)


def quadratic_residue(prime, designFrequency, speedOfSound=343.):
    """
    Well depths of one period of a quadratic residue diffuser.

    Parameters (default), (type):
    ------------------------------

        * prime (), (int):
            prime number N of wells in a period, e.g. 7;

        * designFrequency (), (float):
            lowest frequency of the diffusion, in Hz;

        * speedOfSound (343.), (float):
            in m/s;

    Return (type):
    --------------

        * depths (ndarray):
            depth of each well, in metres: (n^2 mod N) lambda0 / (2 N).
    """
    sequence = np.arange(prime)**2 % prime
    return sequence * speedOfSound / designFrequency / (2. * prime)


def polar_response(depths, wellWidth, frequency, angles=None, incidence=0.,
                   speedOfSound=343.):
    """
    Far-field polar response of a surface of parallel wells, by the
    simple phase model.

    Parameters (default), (type):
    ------------------------------

        * depths (), (array-like):
            depth of each well across the surface, in metres. Repeat
            the depths of one period for several periods; zeros give a
            flat panel;

        * wellWidth (), (float):
            width of each well, in metres;

        * frequency (), (float | array-like):
            frequencies, in Hz;

        * angles (None), (array-like):
            directions of the receivers, in degrees from the normal.
            None takes -90 to 90 in steps of 5, the 37 receivers of
            the measurement standard;

        * incidence (0.), (float):
            direction of the source, in degrees from the normal;

        * speedOfSound (343.), (float):
            in m/s;

    Return (type):
    --------------

        * angles (ndarray):
            directions, in degrees;

        * levels (ndarray):
            (frequencies, receivers), in dB relative to the highest
            value at each frequency.
    """
    depths = np.asarray(depths, dtype=float)
    if angles is None:
        angles = np.arange(-90., 91., 5.)
    angles = np.asarray(angles, dtype=float)
    frequency = np.atleast_1d(np.asarray(frequency, dtype=float))
    position = (np.arange(depths.size) - (depths.size - 1) / 2) * wellWidth
    k = 2 * np.pi * frequency / speedOfSound
    direction = np.sin(np.radians(angles)) + np.sin(np.radians(incidence))
    # (frequencies, receivers, wells)
    phase = -2j * k[:, None, None] * depths[None, None, :] \
        + 1j * k[:, None, None] * position[None, None, :] \
        * direction[None, :, None]
    # Each well is a strip, with the directivity of its width.
    strip = np.sinc(k[:, None] * wellWidth * direction[None, :]
                    / (2 * np.pi))
    pressure = np.abs(np.sum(np.exp(phase), axis=2) * strip)
    with np.errstate(divide='ignore'):
        levels = 20 * np.log10(pressure / np.max(pressure, axis=1,
                                                 keepdims=True))
    return angles, np.maximum(levels, -80.)


class DiffuserPanel(Demo):
    """
    A flat panel and a quadratic residue diffuser of the same size: the
    polar response of each at one frequency, and the diffusion
    coefficient along frequency with the normalized one. The diffuser
    spreads the reflection from its design frequency up; at multiples
    of N times that frequency all the wells act alike and it is a flat
    panel again.
    """

    title = 'Diffuser'
    figureSize = (10.5, 7)
    sliders = (('frequency', 'Frequency of the polar response [Hz]', 200.,
                6000., 1500., 50.),
               ('design', 'Design frequency [Hz]', 250., 2000., 500., 50.),
               ('width', 'Well width [cm]', 2., 12., 6., 0.5),
               ('periods', 'Periods', 1., 6., 3., 1.))
    choices = (('prime', 'Wells in a period', ('7', '5', '11', '13')),)

    def build(self, area):
        grid = area.subgridspec(1, 2, wspace=0.3)
        self.polarAxes = self.figure.add_subplot(grid[0], projection='polar')
        self.coefficientAxes = self.figure.add_subplot(grid[1])

    def draw(self):
        prime = int(self.values['prime'])
        width = self.values['width'] / 100.
        depths = np.tile(quadratic_residue(prime, self.values['design']),
                         int(self.values['periods']))
        flat = np.zeros(depths.size)
        frequency = np.geomspace(200., 6000., 60)
        angles, diffuser = polar_response(depths, width, frequency)
        _, reference = polar_response(flat, width, frequency)
        self.frequency = frequency
        self.d = diffusion_coefficient(diffuser)
        self.dReference = diffusion_coefficient(reference)
        self.dNormalized = normalized_coefficient(self.d, self.dReference)
        _, one = polar_response(depths, width, self.values['frequency'])
        _, oneFlat = polar_response(flat, width, self.values['frequency'])
        axes = self.polarAxes
        axes.clear()
        axes.set_theta_zero_location('N')
        axes.set_thetamin(-90)
        axes.set_thetamax(90)
        axes.plot(np.radians(angles), np.maximum(oneFlat[0], -40),
                  color='0.6', label='flat panel')
        axes.plot(np.radians(angles), np.maximum(one[0], -40), color='C0',
                  label='diffuser')
        axes.set_ylim(-40, 0)
        axes.legend(loc='lower center', fontsize=8, ncol=2)
        axes = self.coefficientAxes
        axes.clear()
        axes.semilogx(frequency, self.dReference, color='0.6',
                      label='flat panel')
        axes.semilogx(frequency, self.d, color='C0', label='diffuser')
        axes.semilogx(frequency, self.dNormalized, 'C3--',
                      label='normalized')
        axes.axvline(self.values['frequency'], color='0.6', linestyle=':')
        axes.set_ylim(-0.1, 1.05)
        axes.set_xlabel('Frequency [Hz]')
        axes.set_ylabel('Diffusion coefficient')
        axes.legend(loc='upper left', fontsize=8)
