# -*- coding: utf-8 -*-
"""
More circuits of the electroacoustics course: the muffler as a lumped
circuit, and the condenser, dynamic and pressure-gradient microphones.

They continue `pytta.edu.analogies` with four more devices:

    * the muffler with one expansion chamber, at low frequencies, is an
      acoustic circuit in direct analogy: the inlet tube is a mass and a
      resistance, the chamber a compliance to the static pressure, and
      the outlet tube a mass and a resistance in series with the
      radiation impedance of its mouth. The response is the pressure
      on the radiation resistance over the pressure at the inlet;
    * in a condenser microphone the pressure moves a diaphragm against
      its own stiffness and that of the air behind it, and the
      polarization voltage E0 turns the displacement x into the
      open-circuit voltage E0 x / h0, with h0 the gap to the backplate.
      Below the resonance of the diaphragm the displacement follows the
      pressure, so the response is flat: it is stiffness controlled;
    * in a dynamic microphone a coil on the diaphragm gives Bl times its
      velocity. A flat response needs the velocity to follow the
      pressure, so the diaphragm is resistance controlled, with a
      heavily damped resonance in the middle of the band;
    * a pressure-gradient microphone, as a ribbon, is driven by the
      difference of pressure between its two faces, which grows with the
      frequency and with the cosine of the angle: j k d cos(theta) times
      the pressure, for a path d between the faces much shorter than the
      wavelength. A flat response needs the velocity to fall with the
      frequency, so it is mass controlled, with its resonance below the
      band, and its pattern is the figure of eight.

The equations were derived here from those descriptions, with the lumped
elements of `pytta.edu.analogies`. They are low-frequency models, to be
checked against a textbook before they support a design.

Available functions and windows:

    >>> pytta.edu.transducers.piston_radiation(frequencies, radius)
    >>> pytta.edu.transducers.muffler(frequencies, volume, tubeLength,
    ...                               tubeRadius)
    >>> pytta.edu.transducers.condenser_microphone(frequencies, radius,
    ...                                            gap, E0, Mm, Cm, Rm)
    >>> pytta.edu.transducers.dynamic_microphone(frequencies, Bl, area,
    ...                                          Mm, Cm, Rm)
    >>> pytta.edu.transducers.gradient_microphone(frequencies, Bl, area,
    ...                                           path, Mm, Cm, Rm)
    >>> pytta.edu.transducers.MufflerCircuitDemo()
    >>> pytta.edu.transducers.MicrophoneResponseDemo()
"""

import numpy as np

from ._demo import Demo
from .analogies import Circuit, RHO0, C0, ETA, acoustic_compliance


__all__ = ['piston_radiation', 'muffler', 'condenser_microphone',
           'dynamic_microphone', 'gradient_microphone',
           'MufflerCircuitDemo', 'MicrophoneResponseDemo']


def piston_radiation(frequencies, radius):
    """
    Acoustic radiation impedance of the mouth of a tube in a large
    baffle, at low frequencies (k a much below 1).

    Return (type):
    --------------

        * Rra (ndarray):
            radiation resistance, rho0 w^2 / (2 pi c0), in Pa s/m3;

        * Mra (float):
            radiation mass, 8 rho0 / (3 pi^2 a), in kg/m4, the air that
            moves with the mouth.
    """
    w = 2 * np.pi * np.asarray(frequencies, dtype=float)
    return RHO0 * w**2 / (2 * np.pi * C0), 8 * RHO0 / (3 * np.pi**2 * radius)


def muffler(frequencies, volume, tubeLength, tubeRadius):
    """
    Response of a muffler with one expansion chamber, as a lumped
    acoustic circuit: the pressure on the radiation resistance of the
    outlet over the pressure applied to the inlet.

    The two tubes are equal. Each is a mass rho0 l / (pi a^2) and a
    resistance 8 eta l / (pi a^4), and the outlet also carries the
    radiation mass and resistance of `piston_radiation`. The chamber is
    the compliance V / (rho0 c0^2). The circuit holds while the chamber
    and the tubes are much shorter than the wavelength.

    Parameters (default), (type):
    ------------------------------

        * frequencies (), (array-like):
            frequencies, in Hz;

        * volume (), (float):
            volume of the chamber, in m3;

        * tubeLength, tubeRadius (), (float):
            length and radius of the inlet and outlet tubes, in metres;

    Return (type):
    --------------

        * response (ndarray):
            complex ratio of the two pressures;

        * f0 (float):
            resonance of the chamber with the two tubes side by side,
            1 / (2 pi) ((1 / Ma1 + 1 / Ma2) / Ca)^(1/2), in Hz. Above it
            the muffler attenuates.
    """
    f = np.atleast_1d(np.asarray(frequencies, dtype=float))
    Ma = RHO0 * tubeLength / (np.pi * tubeRadius**2)
    Ra = 8 * ETA * tubeLength / (np.pi * tubeRadius**4)
    Ca = acoustic_compliance(volume)
    Rra, Mra = piston_radiation(f, tubeRadius)
    response = np.empty(f.size, dtype=complex)
    for n, frequency in enumerate(f):
        circuit = Circuit()
        circuit.voltage('inlet', 'Pin', 0, 1.)
        circuit.resistor('Pin', 'a', Ra)
        circuit.inductor('a', 'P1', Ma)
        circuit.capacitor('P1', 0, Ca)
        circuit.resistor('P1', 'b', Ra)
        circuit.inductor('b', 'mouth', Ma + Mra)
        circuit.resistor('mouth', 0, Rra[n])
        response[n] = circuit.solve([frequency])['mouth'][0]
    f0 = np.sqrt((1 / Ma + 1 / (Ma + Mra)) / Ca) / (2 * np.pi)
    return response, float(f0)


def _mechanical(frequencies, Mm, Cm, Rm):
    w = 2 * np.pi * np.asarray(frequencies, dtype=float)
    with np.errstate(divide='ignore'):
        return w, Rm + 1j * (w * Mm - 1 / (w * Cm))


def condenser_microphone(frequencies, radius, gap, E0, Mm, Cm, Rm):
    """
    Open-circuit sensitivity of a condenser microphone, in V/Pa.

    The force p S on the diaphragm meets its mass, resistance and
    compliance and the stiffness of the air between it and the
    backplate, whose volume S h0 has the mechanical compliance
    h0 / (rho0 c0^2 S). The displacement x gives the voltage E0 x / h0.

    Parameters (default), (type):
    ------------------------------

        * frequencies (), (array-like):
            frequencies, in Hz;

        * radius (), (float):
            radius of the diaphragm, in metres;

        * gap (), (float):
            distance h0 between diaphragm and backplate, in metres;

        * E0 (), (float):
            polarization voltage, in volts;

        * Mm, Cm, Rm (), (float):
            mass in kg, compliance in m/N and resistance in N s/m of
            the diaphragm;

    Return (type):
    --------------

        * sensitivity (ndarray):
            complex e0 / p, in V/Pa;

        * f0 (float):
            resonance of the diaphragm with the air behind it, in Hz;

        * flat (float):
            sensitivity well below the resonance, E0 S C / h0, with C
            the compliance of the diaphragm and of the air together.
    """
    area = np.pi * radius**2
    air = gap / (RHO0 * C0**2 * area)
    total = Cm * air / (Cm + air)
    w, Zm = _mechanical(frequencies, Mm, total, Rm)
    with np.errstate(divide='ignore', invalid='ignore'):
        displacement = area / (1j * w * Zm)
    return (E0 / gap * displacement,
            float(1 / (2 * np.pi * np.sqrt(Mm * total))),
            float(E0 * area * total / gap))


def dynamic_microphone(frequencies, Bl, area, Mm, Cm, Rm):
    """
    Open-circuit sensitivity of a dynamic pressure microphone, in V/Pa:
    Bl v / p, with the velocity v = p S / Zm of the diaphragm. At the
    resonance it is Bl S / Rm, and a large Rm keeps it near that value
    over a wide band.

    Return (type):
    --------------

        * sensitivity (ndarray):
            complex e0 / p, in V/Pa;

        * f0 (float):
            resonance of the diaphragm, in Hz.
    """
    _, Zm = _mechanical(frequencies, Mm, Cm, Rm)
    return Bl * area / Zm, float(1 / (2 * np.pi * np.sqrt(Mm * Cm)))


def gradient_microphone(frequencies, Bl, area, path, Mm, Cm, Rm, theta=0.):
    """
    Open-circuit sensitivity of a pressure-gradient microphone, in V/Pa,
    for a plane wave from the angle `theta` to its axis, in radians.

    The force on the diaphragm is S p j k d cos(theta), from the
    difference of pressure across the path d between its two faces, for
    k d much below 1. Above the resonance the diaphragm is a mass, and
    the sensitivity is Bl S d cos(theta) / (c0 Mm) at every frequency.

    Return (type):
    --------------

        * sensitivity (ndarray):
            complex e0 / p, in V/Pa;

        * flat (float):
            sensitivity on the axis well above the resonance,
            Bl S d / (c0 Mm).
    """
    w, Zm = _mechanical(frequencies, Mm, Cm, Rm)
    force = area * 1j * w / C0 * path * np.cos(theta)
    return Bl * force / Zm, float(Bl * area * path / (C0 * Mm))


class MufflerCircuitDemo(Demo):
    """
    A muffler as a lumped circuit: how its response changes with
    the volume of the chamber and with the radius of the tubes.
    """

    title = 'Muffler as an acoustic circuit'
    sliders = (('volume', 'Chamber volume [l]', 0.2, 20., 2., 0.1),
               ('length', 'Tube length [mm]', 20., 300., 100., 5.),
               ('radius', 'Tube radius [mm]', 2., 30., 10., 0.5))

    def build(self, area):
        self.axes = self.figure.add_subplot(area)
        self.axes.set_xlabel('Frequency [Hz]')
        self.axes.set_ylabel('Pressure at the outlet over the inlet [dB]')
        self._frequency = np.geomspace(5., 2000., 300)
        self._line, = self.axes.semilogx(self._frequency, self._frequency,
                                         color='tab:blue')
        self.axes.set_ylim(-140, -20)

    def _solve(self):
        return muffler(self._frequency, self.values['volume'] * 1e-3,
                       self.values['length'] * 1e-3,
                       self.values['radius'] * 1e-3)

    @property
    def resonance(self):
        """Resonance of the muffler, in Hz."""
        return self._solve()[1]

    def draw(self):
        response, f0 = self._solve()
        level = 20 * np.log10(np.abs(response))
        self._line.set_ydata(level)
        self.axes.set_ylim(np.min(level) - 5, np.max(level) + 5)
        self.axes.set_title('resonance at %.0f Hz' % f0, fontsize=9)


class MicrophoneResponseDemo(Demo):
    """
    Why each kind of microphone has its diaphragm built as it is: the
    response of a condenser, a dynamic and a pressure-gradient capsule
    as the resonance and the damping of the diaphragm change.
    """

    title = 'Response of microphone capsules'
    sliders = (('resonance', 'Diaphragm resonance [Hz]', 20., 20000.,
                1000., 10.),
               ('quality', 'Quality factor of the diaphragm', 0.1, 20., 1.,
                0.1))
    choices = (('kind', 'Capsule', ('condenser', 'dynamic',
                                    'pressure gradient')),)

    def build(self, area):
        self.axes = self.figure.add_subplot(area)
        self.axes.set_xlabel('Frequency [Hz]')
        self.axes.set_ylabel('Sensitivity [dB re its highest value]')
        self._frequency = np.geomspace(20., 20000., 400)
        self._line, = self.axes.semilogx(self._frequency, self._frequency,
                                         color='tab:red')
        self.axes.set_ylim(-40, 3)

    def response(self):
        """Magnitude of the sensitivity at the frequencies of the plot,
        in V/Pa."""
        f0, Q = self.values['resonance'], self.values['quality']
        Mm = 1e-5
        Cm = 1 / ((2 * np.pi * f0)**2 * Mm)
        Rm = 2 * np.pi * f0 * Mm / Q
        f = self._frequency
        if self.values['kind'] == 'condenser':
            w, Zm = _mechanical(f, Mm, Cm, Rm)
            return np.abs(1e-4 / (1j * w * Zm))
        if self.values['kind'] == 'dynamic':
            return np.abs(dynamic_microphone(f, 1., 1e-4, Mm, Cm, Rm)[0])
        return np.abs(gradient_microphone(f, 1., 1e-4, 0.01, Mm, Cm, Rm)[0])

    @property
    def flatBand(self):
        """Lowest and highest frequency of the plot within 3 dB of the
        highest sensitivity, in Hz."""
        level = 20 * np.log10(self.response())
        inside = self._frequency[level >= np.max(level) - 3]
        return float(inside[0]), float(inside[-1])

    def draw(self):
        level = 20 * np.log10(self.response())
        self._line.set_ydata(level - np.max(level))
        low, high = self.flatBand
        control = {'condenser': 'stiffness controlled, flat below the '
                                'resonance',
                   'dynamic': 'resistance controlled, flat around the '
                              'resonance',
                   'pressure gradient': 'mass controlled, flat above the '
                                        'resonance'}[self.values['kind']]
        self.axes.set_title('%s: within 3 dB from %.0f to %.0f Hz'
                            % (control, low, high), fontsize=9)
