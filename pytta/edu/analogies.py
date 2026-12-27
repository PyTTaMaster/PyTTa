# -*- coding: utf-8 -*-
"""
Electrical, mechanical and acoustic analogies, and the circuits of
electroacoustic devices.

A mass on a spring, the air in a bottle and a coil with a capacitor obey
the same equation, so a mechanical or an acoustic system can be drawn and
solved as an electrical circuit. There are two ways of drawing it:

    * direct, or impedance, analogy: force or sound pressure is the
      voltage, and velocity or volume velocity the current. A mass is an inductor, a compliance a capacitor, a
      resistance a resistor, and impedances add in series as the drawing
      of the device suggests for elements that move together;
    * inverse, or mobility, analogy: velocity is the voltage and force
      the current. A mass is a capacitor, a compliance an inductor and a
      resistance a resistor of 1 / Rm, and the circuit has the shape of
      the device, with masses tied to the ground;
    * an electrodynamic transducer couples the electrical side, in direct
      analogy, to the mechanical side in inverse analogy, through a
      transformer of ratio Bl:1: V = Bl x velocity, I = F / Bl.

`Circuit` solves any such circuit, with impedances, sources and ideal
transformers, at a set of frequencies. The functions give the usual lumped
elements (the compliance of a volume of air, the mass and the resistance
of a narrow tube) and three worked examples: the mass on a spring, the
bottle as a Helmholtz resonator, and the loudspeaker.

Available classes, functions and windows:

    >>> pytta.edu.analogies.Circuit()
    >>> pytta.edu.analogies.mechanical(kind, value, analogy)
    >>> pytta.edu.analogies.acoustic_compliance(volume)
    >>> pytta.edu.analogies.tube(length, radius)
    >>> pytta.edu.analogies.mass_spring(frequencies, Mm, Cm, Rm)
    >>> pytta.edu.analogies.bottle(frequencies, volume, neckLength,
    ...                            neckRadius)
    >>> pytta.edu.analogies.loudspeaker(frequencies, Re, Le, Bl, Mm, Cm, Rm)
    >>> pytta.edu.analogies.BottleDemo()
    >>> pytta.edu.analogies.LoudspeakerDemo()
"""

import numpy as np

from ._demo import Demo


__all__ = ['Circuit', 'mechanical', 'acoustic_compliance', 'tube',
           'mass_spring', 'bottle', 'loudspeaker', 'BottleDemo',
           'LoudspeakerDemo']

RHO0 = 1.21       # density of air, in kg/m3
C0 = 343.         # speed of sound in air, in m/s
ETA = 1.84e-5     # viscosity of air, in Pa s


class Circuit(object):
    """
    A linear circuit of impedances, sources and ideal transformers,
    solved at a set of frequencies by nodal analysis.

    The nodes have any names, and the node 0 is the ground: the static
    frame of a mechanical circuit in inverse analogy, or the static
    pressure of an acoustic one.

        >>> circuit = Circuit()
        >>> circuit.voltage('source', 'in', 0, 1.)
        >>> circuit.resistor('in', 'out', 1000.)
        >>> circuit.capacitor('out', 0, 1e-6)
        >>> solution = circuit.solve([10., 159.15, 10000.])
        >>> solution['out']          # voltage of the node, complex
        >>> solution['source']       # current through the source
    """

    def __init__(self):
        self._elements, self._sources, self._transformers = [], [], []
        self._nodes = [0]

    def _node(self, name):
        if name not in self._nodes:
            self._nodes.append(name)
        return name

    def impedance(self, a, b, value):
        """
        Put an impedance between the nodes `a` and `b`: a number, or a
        function of the angular frequency w that returns it.
        """
        self._elements.append((self._node(a), self._node(b), value))

    def resistor(self, a, b, R):
        """A resistor of R ohms."""
        self.impedance(a, b, float(R))

    def inductor(self, a, b, L):
        """An inductor, with the impedance j w L."""
        self.impedance(a, b, lambda w, L=float(L): 1j * w * L)

    def capacitor(self, a, b, C):
        """A capacitor, with the impedance 1 / (j w C)."""
        self.impedance(a, b, lambda w, C=float(C): 1 / (1j * w * C))

    def voltage(self, name, a, b, value=1.):
        """
        A voltage source of the given complex amplitude, with its
        positive terminal at `a`. The solution has its current under
        `name`, positive when it leaves the source through `a`.
        """
        self._sources.append(('V', name, self._node(a), self._node(b),
                              complex(value)))

    def current(self, name, a, b, value=1.):
        """A current source that drives the given complex amplitude from
        the node `a` to the node `b` through itself, so into `b`."""
        self._sources.append(('I', name, self._node(a), self._node(b),
                              complex(value)))

    def transformer(self, a, b, c, d, ratio):
        """
        An ideal transformer of ratio n:1 with the primary between `a`
        and `b` and the secondary between `c` and `d`:
        V_ab = n V_cd and I_secondary = n I_primary. An impedance Z on
        the secondary is seen as n^2 Z from the primary.
        """
        self._transformers.append((self._node(a), self._node(b),
                                   self._node(c), self._node(d),
                                   float(ratio)))

    def solve(self, frequencies):
        """
        Solve the circuit at the given frequencies, in Hz.

        Return (type):
        --------------

            * solution (dict):
                the complex voltage of each node by its name, the
                current of each voltage source by its name, and
                'frequency'.
        """
        frequencies = np.atleast_1d(np.asarray(frequencies, dtype=float))
        nodes = [name for name in self._nodes if name != 0]
        index = {name: k for k, name in enumerate(nodes)}
        voltages = [source for source in self._sources if source[0] == 'V']
        numNodes, numV = len(nodes), len(voltages)
        size = numNodes + numV + len(self._transformers)
        result = np.zeros((frequencies.size, size), dtype=complex)
        for k, frequency in enumerate(frequencies):
            w = 2 * np.pi * frequency
            A = np.zeros((size, size), dtype=complex)
            rhs = np.zeros(size, dtype=complex)

            def stamp(row, node, value):
                if node != 0:
                    A[row, index[node]] += value

            for a, b, value in self._elements:
                Y = 1 / (value(w) if callable(value) else value)
                for p, q in ((a, b), (b, a)):
                    if p != 0:
                        A[index[p], index[p]] += Y
                        stamp(index[p], q, -Y)
            for kind, name, a, b, value in self._sources:
                if kind == 'I':
                    if a != 0:
                        rhs[index[a]] -= value
                    if b != 0:
                        rhs[index[b]] += value
            for n, (_, name, a, b, value) in enumerate(voltages):
                row = numNodes + n
                # The unknown is the current that leaves the source at a.
                if a != 0:
                    A[index[a], row] -= 1
                if b != 0:
                    A[index[b], row] += 1
                stamp(row, a, 1)
                stamp(row, b, -1)
                rhs[row] = value
            for n, (a, b, c, d, ratio) in enumerate(self._transformers):
                row = numNodes + numV + n
                # The unknown is the primary current, into the device at a.
                for node, value in ((a, 1), (b, -1), (c, -ratio),
                                    (d, ratio)):
                    if node != 0:
                        A[index[node], row] += value
                stamp(row, a, 1)
                stamp(row, b, -1)
                stamp(row, c, -ratio)
                stamp(row, d, ratio)
            result[k] = np.linalg.solve(A, rhs)
        solution = {name: result[:, index[name]] for name in nodes}
        for n, (_, name, _, _, _) in enumerate(voltages):
            solution[name] = result[:, numNodes + n]
        solution['frequency'] = frequencies
        return solution


def mechanical(kind, value, analogy='direct'):
    """
    The electrical element that stands for a mechanical one.

    Parameters (default), (type):
    ------------------------------

        * kind (), (str):
            'mass' (Mm in kg), 'compliance' (Cm in m/N) or 'resistance'
            (Rm in N s/m);

        * value (), (float):
            value of the mechanical element;

        * analogy ('direct'), (str):
            'direct' (force as voltage) or 'inverse' (velocity as
            voltage);

    Return (type):
    --------------

        * element (str):
            'inductor', 'capacitor' or 'resistor';

        * value (float):
            value of the electrical element. In the inverse analogy a
            mass Mm is a capacitor of Mm, a compliance Cm an inductor of
            Cm, and a resistance Rm a resistor of 1 / Rm.
    """
    table = {('mass', 'direct'): ('inductor', value),
             ('compliance', 'direct'): ('capacitor', value),
             ('resistance', 'direct'): ('resistor', value),
             ('mass', 'inverse'): ('capacitor', value),
             ('compliance', 'inverse'): ('inductor', value),
             ('resistance', 'inverse'): ('resistor', 1 / value)}
    if (kind, analogy) not in table:
        raise ValueError("'kind' is 'mass', 'compliance' or 'resistance', "
                         "and 'analogy' is 'direct' or 'inverse'.")
    return table[(kind, analogy)]


def acoustic_compliance(volume):
    """
    Acoustic compliance of a closed volume of air, in m3/Pa:
    Ca = V / (rho0 c0^2). The air in the volume acts as a spring.
    """
    return volume / (RHO0 * C0**2)


def tube(length, radius):
    """
    Acoustic mass and resistance of a narrow tube, as the neck of a
    bottle: Ma = 4/3 rho0 l / (pi a^2), in kg/m4, and
    Ra = 8 eta l / (pi a^4), in Pa s/m3, the values of a viscous flow
    with a parabolic profile.

    Return (type):
    --------------

        * Ma (float):
            acoustic mass;

        * Ra (float):
            acoustic resistance.
    """
    return (4 / 3 * RHO0 * length / (np.pi * radius**2),
            8 * ETA * length / (np.pi * radius**4))


def mass_spring(frequencies, Mm, Cm, Rm):
    """
    Mechanical impedance of a mass on a spring with a damper, driven by
    a force: Zm = Rm + j (w Mm - 1 / (w Cm)), the series circuit of the
    direct analogy, since the three share the velocity.

    Return (type):
    --------------

        * Zm (ndarray):
            mechanical impedance F / v, in N s/m;

        * f0 (float):
            resonance frequency, 1 / (2 pi (Mm Cm)^(1/2)), in Hz, where
            the impedance is Rm and the velocity is highest.
    """
    w = 2 * np.pi * np.asarray(frequencies, dtype=float)
    with np.errstate(divide='ignore'):
        Zm = Rm + 1j * (w * Mm - 1 / (w * Cm))
    return Zm, float(1 / (2 * np.pi * np.sqrt(Mm * Cm)))


def bottle(frequencies, volume, neckLength, neckRadius):
    """
    Acoustic impedance of a bottle seen from its mouth, as a Helmholtz
    resonator:
    Za = Ra + j (w Ma - 1 / (w Ca)), with the air of the neck as a mass
    and a resistance and the air of the body as a compliance.

    Parameters (default), (type):
    ------------------------------

        * frequencies (), (array-like):
            frequencies, in Hz;

        * volume (), (float):
            volume of the body of the bottle, in m3;

        * neckLength, neckRadius (), (float):
            length and radius of the neck, in metres;

    Return (type):
    --------------

        * Za (ndarray):
            acoustic impedance p / q, in Pa s/m3;

        * f0 (float):
            resonance frequency, 1 / (2 pi (Ma Ca)^(1/2)), in Hz: the
            note heard when blowing across the mouth.
    """
    Ca = acoustic_compliance(volume)
    Ma, Ra = tube(neckLength, neckRadius)
    w = 2 * np.pi * np.asarray(frequencies, dtype=float)
    with np.errstate(divide='ignore'):
        Za = Ra + 1j * (w * Ma - 1 / (w * Ca))
    return Za, float(1 / (2 * np.pi * np.sqrt(Ma * Ca)))


def loudspeaker(frequencies, Re, Le, Bl, Mm, Cm, Rm, voltage=1.):
    """
    Electrical impedance and cone velocity of an electrodynamic
    loudspeaker, with its circuit solved as it is drawn.

    The electrical side, in direct analogy, has the resistance Re and
    the inductance Le of the voice coil. A transformer of ratio Bl:1
    couples it to the mechanical side in inverse analogy, where the
    velocity is the voltage of a node tied to the ground by the moving
    mass (a capacitor of Mm), the suspension (an inductor of Cm) and
    the mechanical resistance (a resistor of 1 / Rm). The radiation
    load is left out, as for a driver in a vacuum, or it can be added to
    Mm and Rm.

    Parameters (default), (type):
    ------------------------------

        * frequencies (), (array-like):
            frequencies, in Hz;

        * Re, Le (), (float):
            resistance, in ohms, and inductance, in henries, of the
            voice coil;

        * Bl (), (float):
            force factor, in T m;

        * Mm, Cm, Rm (), (float):
            moving mass in kg, compliance of the suspension in m/N and
            mechanical resistance in N s/m;

        * voltage (1.), (float):
            amplitude of the voltage at the terminals, in volts;

    Return (type):
    --------------

        * Ze (ndarray):
            electrical impedance at the terminals, in ohms, which is
            Re + j w Le + Bl^2 / Zm;

        * velocity (ndarray):
            velocity of the cone, in m/s.
    """
    circuit = Circuit()
    circuit.voltage('source', 'terminal', 0, voltage)
    circuit.resistor('terminal', 'coil', Re)
    circuit.inductor('coil', 'emf', Le)
    circuit.transformer('emf', 0, 'cone', 0, Bl)
    circuit.capacitor('cone', 0, mechanical('mass', Mm, 'inverse')[1])
    circuit.inductor('cone', 0, mechanical('compliance', Cm, 'inverse')[1])
    circuit.resistor('cone', 0, mechanical('resistance', Rm, 'inverse')[1])
    solution = circuit.solve(frequencies)
    return voltage / solution['source'], solution['cone']


class BottleDemo(Demo):
    """
    The acoustic impedance of a bottle as its volume and its neck
    change, with the resonance at which it sings when blown.
    """

    title = 'Acoustic impedance of a bottle'
    sliders = (('volume', 'Volume [ml]', 100., 2000., 750., 10.),
               ('length', 'Neck length [mm]', 10., 150., 70., 1.),
               ('radius', 'Neck radius [mm]', 3., 20., 9.5, 0.5))

    def build(self, area):
        self.axes = self.figure.add_subplot(area)
        self.axes.set_xlabel('Frequency [Hz]')
        self.axes.set_ylabel('Acoustic impedance [Pa s/m3]')
        self._frequency = np.linspace(20., 400., 400)
        self._real, = self.axes.plot(self._frequency, 0 * self._frequency,
                                     label='real part', color='tab:blue')
        self._imag, = self.axes.plot(self._frequency, 0 * self._frequency,
                                     label='imaginary part',
                                     color='tab:red')
        self.axes.axhline(0, color='0.6', linewidth=0.6)
        self.axes.legend(fontsize=8, loc='lower right')

    def _solve(self):
        return bottle(self._frequency, self.values['volume'] * 1e-6,
                      self.values['length'] * 1e-3,
                      self.values['radius'] * 1e-3)

    @property
    def resonance(self):
        """Resonance frequency of the bottle, in Hz."""
        return self._solve()[1]

    def draw(self):
        Za, f0 = self._solve()
        self._real.set_ydata(Za.real)
        self._imag.set_ydata(Za.imag)
        span = np.max(np.abs(Za.imag))
        self.axes.set_ylim(-span, span)
        self.axes.set_title('resonance at %.0f Hz' % f0, fontsize=9)

    def sound(self):
        time = np.arange(44100) / 44100
        return 0.4 * np.sin(2 * np.pi * self.resonance * time), 44100


class LoudspeakerDemo(Demo):
    """
    The electrical impedance and the cone velocity of a loudspeaker, as
    each element of its circuit changes: the force factor, the mass, the
    suspension and the losses.
    """

    title = 'Electrodynamic loudspeaker'
    figureSize = (10, 7.5)
    sliders = (('Bl', 'Force factor Bl [T m]', 1., 20., 7., 0.1),
               ('Mm', 'Moving mass [g]', 2., 100., 15., 0.5),
               ('Cm', 'Compliance [mm/N]', 0.1, 3., 1., 0.05),
               ('Rm', 'Mechanical resistance [N s/m]', 0.2, 10., 1.5, 0.1),
               ('Re', 'Coil resistance [ohm]', 2., 16., 6., 0.1))

    def build(self, area):
        grid = area.subgridspec(2, 1, hspace=0.3)
        self.impedanceAxes = self.figure.add_subplot(grid[0])
        self.velocityAxes = self.figure.add_subplot(
            grid[1], sharex=self.impedanceAxes)
        self._frequency = np.geomspace(10., 2000., 300)
        self._impedance, = self.impedanceAxes.semilogx(
            self._frequency, self._frequency, color='tab:blue')
        self._velocity, = self.velocityAxes.semilogx(
            self._frequency, self._frequency, color='tab:red')
        self.impedanceAxes.set_ylabel('|Ze| [ohm]')
        self.velocityAxes.set_ylabel('Cone velocity [mm/s] for 1 V')
        self.velocityAxes.set_xlabel('Frequency [Hz]')

    def _solve(self):
        v = self.values
        return loudspeaker(self._frequency, v['Re'], 0.5e-3, v['Bl'],
                           v['Mm'] * 1e-3, v['Cm'] * 1e-3, v['Rm'])

    @property
    def resonance(self):
        """Resonance frequency of the driver, in Hz."""
        return float(1 / (2 * np.pi * np.sqrt(self.values['Mm'] * 1e-3
                                              * self.values['Cm'] * 1e-3)))

    @property
    def peak(self):
        """Highest value of the magnitude of the impedance, in ohms."""
        return float(np.max(np.abs(self._solve()[0])))

    def draw(self):
        Ze, velocity = self._solve()
        self._impedance.set_ydata(np.abs(Ze))
        self._velocity.set_ydata(1000 * np.abs(velocity))
        self.impedanceAxes.set_ylim(0, 1.1 * np.max(np.abs(Ze)))
        self.velocityAxes.set_ylim(0, 1100 * np.max(np.abs(velocity)))
        self.impedanceAxes.set_title(
            'resonance at %.0f Hz, where the impedance reaches Re + Bl^2 / '
            'Rm = %.1f ohm' % (self.resonance, self.values['Re']
                               + self.values['Bl']**2 / self.values['Rm']),
            fontsize=9)
