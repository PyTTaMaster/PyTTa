# -*- coding: utf-8 -*-
"""
Statistical energy analysis (SEA): sound and vibration at high
frequencies as a flow of energy between subsystems.

At high frequencies a room or a plate has so many modes in each band
that their details stop mattering. SEA keeps one number for each
subsystem, its energy in the band, and writes the balance of power:
what is put into a subsystem is dissipated in it or passed on,

    P_i = w (eta_i E_i + sum over j of (eta_ij E_i - eta_ji E_j))

with the loss factor eta_i of each subsystem and the coupling loss
factor eta_ij from i to j. The two directions of a coupling are tied by
the modal densities, n_i eta_ij = n_j eta_ji, so that energy flows from
the subsystem with more energy in each mode to the one with less, as
heat does.

    * `solve` solves the balance for the energies;
    * `reciprocal` gives the coupling in the other direction;
    * the functions for rooms and plates give the modal densities, the
      loss factors and the coupling loss factors of the commonest case
      in building acoustics: a room, a wall and another room;
    * `room_level` turns the energy of a room into its sound pressure
      level.

Two rooms coupled through a wall, with the wall as a subsystem that
resonates and a direct path for what the mass law lets through,
reproduce the classical level difference D = R + 10 lg(A / S), and show
which path carries the sound.

SEA holds when each subsystem has several modes in the band and the
coupling is weak. At low frequencies, where modes are few, it gives the
average over many similar buildings and not any one of them.

The expressions are the usual ones (Lyon and DeJong, "Theory and
application of statistical energy analysis"; Craik, "Sound transmission
through buildings using statistical energy analysis"), written from
memory and checked by the tests against the classical results.

Available functions and window:

    >>> pytta.sea.solve(frequency, lossFactors, coupling, powers)
    >>> pytta.sea.reciprocal(coupling, densityFrom, densityTo)
    >>> pytta.sea.room_modal_density(frequency, volume)
    >>> pytta.sea.room_loss_factor(frequency, reverberationTime)
    >>> pytta.sea.room_to_room(frequency, area, tau, volume)
    >>> pytta.sea.plate_modal_density(area, thickness, longitudinalSpeed)
    >>> pytta.sea.plate_to_room(frequency, surfaceMass, radiationEfficiency)
    >>> pytta.sea.room_level(energy, volume)
    >>> pytta.sea.SEAPanel()
"""

import numpy as np

from .edu._demo import Demo
from .edu.insulation import BANDS


__all__ = ['solve', 'reciprocal', 'room_modal_density', 'room_loss_factor',
           'room_to_room', 'plate_modal_density', 'plate_to_room',
           'room_level', 'SEAPanel']

RHO0, C0 = 1.21, 343.


def solve(frequency, lossFactors, coupling, powers):
    """
    Energies of the subsystems from the balance of power, at one
    frequency.

    Parameters (default), (type):
    ------------------------------

        * frequency (), (float):
            centre frequency of the band, in Hz;

        * lossFactors (), (array-like):
            loss factor of each subsystem;

        * coupling (), (array-like):
            coupling loss factors, a square matrix with eta_ij, from
            subsystem i to subsystem j, in row i and column j. The
            diagonal is not used;

        * powers (), (array-like):
            power put into each subsystem, in watts;

    Return (type):
    --------------

        * energies (ndarray):
            energy of each subsystem in the band, in joules.
    """
    eta = np.asarray(lossFactors, dtype=float)
    coupling = np.array(coupling, dtype=float)
    np.fill_diagonal(coupling, 0.)
    if coupling.shape != (eta.size, eta.size):
        raise ValueError("The coupling matrix is square, with one row for "
                         "each subsystem.")
    matrix = np.diag(eta + np.sum(coupling, axis=1)) - coupling.T
    return np.linalg.solve(2 * np.pi * frequency * matrix,
                           np.asarray(powers, dtype=float))


def reciprocal(coupling, densityFrom, densityTo):
    """
    Coupling loss factor in the other direction, from the consistency
    relation n_i eta_ij = n_j eta_ji: eta_ji = eta_ij n_i / n_j, with
    the modal densities of the two subsystems.
    """
    return np.asarray(coupling, dtype=float) * densityFrom / densityTo


def room_modal_density(frequency, volume):
    """Modal density of a room, in modes per hertz:
    4 pi f^2 V / c0^3, the leading term at high frequencies."""
    return 4 * np.pi * np.asarray(frequency, dtype=float)**2 * volume \
        / C0**3


def room_loss_factor(frequency, reverberationTime):
    """Loss factor of a room from its reverberation time:
    2.2 / (f T), which is 6 ln(10) / (2 pi f T)."""
    return 6 * np.log(10) / (2 * np.pi * np.asarray(frequency, dtype=float)
                             * reverberationTime)


def room_to_room(frequency, area, tau, volume):
    """
    Coupling loss factor from a room to another through a partition of
    transmission coefficient tau, without the partition as a
    subsystem: c0 S tau / (8 pi f V), with the area S of the partition
    and the volume V of the first room. It is the power that a diffuse
    field sends through the area, c0 S tau E / (4 V), over w E.
    """
    return C0 * area * np.asarray(tau, dtype=float) \
        / (8 * np.pi * np.asarray(frequency, dtype=float) * volume)


def plate_modal_density(area, thickness, longitudinalSpeed):
    """Modal density of the bending waves of a thin plate, in modes
    per hertz: 3^(1/2) S / (h c_L). It does not depend on the
    frequency. c_L is about 5000 m/s in steel and glass, 3500 in
    concrete and 2000 in gypsum board."""
    return np.sqrt(3.) * area / (thickness * longitudinalSpeed)


def plate_to_room(frequency, surfaceMass, radiationEfficiency):
    """
    Coupling loss factor from a plate to a room that it radiates into:
    rho0 c0 sigma / (2 pi f m), with the radiation efficiency sigma of
    the plate and its surface mass m. Sigma is about 1 above the
    critical frequency and small below it.
    """
    return RHO0 * C0 * np.asarray(radiationEfficiency, dtype=float) \
        / (2 * np.pi * np.asarray(frequency, dtype=float) * surfaceMass)


def room_level(energy, volume):
    """Sound pressure level of a room from its energy, in dB re
    20 uPa: the mean square pressure is E rho0 c0^2 / V."""
    with np.errstate(divide='ignore'):
        return 10 * np.log10(np.asarray(energy, dtype=float) * RHO0 * C0**2
                             / volume / 4e-10)


class SEAPanel(Demo):
    """
    Two rooms and the wall between them as three subsystems. Sound gets
    from one room to the other by two paths: straight through the wall
    as a mass, and by making the wall resonate, which then radiates.
    The level difference of each path alone and of both is drawn
    against the classical R + 10 lg(A / S) of the mass law. Above the
    critical frequency of the wall the resonant path takes over, and a
    wall with more damping holds it back.
    """

    title = 'Statistical energy analysis'
    figureSize = (10.5, 7)
    sliders = (('mass', 'Surface mass of the wall [kg/m2]', 10., 400., 100.,
                10.),
               ('critical', 'Critical frequency of the wall [Hz]', 100.,
                3000., 400., 50.),
               ('damping', 'Loss factor of the wall', 0.003, 0.3, 0.02,
                0.001),
               ('time', 'Reverberation time of the rooms [s]', 0.3, 2.5,
                0.6, 0.1))
    choices = (('paths', 'Paths', ('both', 'mass law only',
                                   'resonant only')),)
    volumes = (50., 60.)
    area = 10.

    def build(self, area):
        self.axes = self.figure.add_subplot(area)

    def radiation_efficiency(self, frequency):
        """A simple radiation efficiency for the wall of the panel:
        1 above the critical frequency, falling below it."""
        ratio = frequency / self.values['critical']
        return np.where(ratio >= 1., 1., 0.05 + 0.45 * ratio**2)

    def system(self, frequency, paths):
        """Loss factors and coupling matrix of the three subsystems
        (room, wall, room) at a frequency."""
        V1, V2 = self.volumes
        m, S = self.values['mass'], self.area
        eta = [room_loss_factor(frequency, self.values['time']),
               self.values['damping'],
               room_loss_factor(frequency, self.values['time'])]
        n1 = room_modal_density(frequency, V1)
        n2 = room_modal_density(frequency, V2)
        # Thickness from the mass with the density of concrete.
        nWall = plate_modal_density(S, m / 2300., 3500.)
        coupling = np.zeros((3, 3))
        if paths in ('both', 'resonant only'):
            radiated = plate_to_room(frequency, m,
                                     self.radiation_efficiency(frequency))
            coupling[1, 0] = coupling[1, 2] = radiated
            coupling[0, 1] = reciprocal(radiated, nWall, n1)
            coupling[2, 1] = reciprocal(radiated, nWall, n2)
        if paths in ('both', 'mass law only'):
            tau = self.mass_law(frequency)
            coupling[0, 2] = room_to_room(frequency, S, tau, V1)
            coupling[2, 0] = reciprocal(coupling[0, 2], n1, n2)
        return eta, coupling

    def mass_law(self, frequency):
        """Field-incidence transmission coefficient of the wall as a
        limp mass."""
        normal = 1 + (np.pi * frequency * self.values['mass']
                      / (RHO0 * C0))**2
        return 10**0.5 / normal

    def difference(self, paths):
        """Level difference between the rooms in each band, in dB, for
        the paths given, with the power put into the first room."""
        result = []
        for frequency in BANDS:
            eta, coupling = self.system(frequency, paths)
            energies = solve(frequency, eta, coupling, [1., 0., 0.])
            result.append(room_level(energies[0], self.volumes[0])
                          - room_level(energies[2], self.volumes[1]))
        return np.array(result)

    def draw(self):
        self.D = self.difference(self.values['paths'])
        self.massLaw = self.difference('mass law only')
        self.resonant = self.difference('resonant only')
        # The classical result for the mass law path.
        absorption = 0.161 * self.volumes[1] / self.values['time']
        self.classical = -10 * np.log10(self.mass_law(BANDS)) \
            + 10 * np.log10(absorption / self.area)
        axes = self.axes
        axes.clear()
        axes.semilogx(BANDS, self.classical, color='0.6', linewidth=4,
                      label='classical, mass law')
        axes.semilogx(BANDS, self.massLaw, 'C1--', label='mass law path')
        axes.semilogx(BANDS, self.resonant, 'C2--', label='resonant path')
        axes.semilogx(BANDS, self.D, 'o-', color='C0', markersize=4,
                      label='paths chosen')
        axes.axvline(self.values['critical'], color='C3', linestyle=':')
        axes.set_xticks([125, 250, 500, 1000, 2000])
        axes.set_xticklabels(['125', '250', '500', '1k', '2k'])
        axes.set_xlabel('Frequency [Hz]')
        axes.set_ylabel('Level difference between the rooms [dB]')
        axes.legend(loc='upper left', fontsize=8)
